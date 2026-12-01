//! QMC5883P magnetometer (HW-246 "GY-271" board): MCU-paced single measurements -> task -> ring
//! -> `take_batch()`.
//!
//! Not the older QMC5883L: different address and register map, and the board's DRDY pin is dead
//! with this chip. Each tick of a 50 Hz MCU timer reads the result of the measurement started at
//! the previous tick, then starts the next one (single mode). Reads only ever happen while the
//! chip is idle, because what it does when read mid-measurement was tested to be bad:
//! - free-running and polling the status register lost ~1 sample in 10 (a read right as the
//!   chip stores its result makes it drop that result)
//! - reading before the result is stored (~2 ms after the start, measured) quietly returns the
//!   previous measurement, so the data runs one sample late; the DRDY status bit is already set
//!   by then, so it can't be used to tell
//! Rate and timestamps come from the MCU clock. The chip has no FIFO. If the executor stalls past
//! a whole period (vl53l5cx's blocking readout can), those slots are counted as lost.
//! Raw sensor axes, raw LSB values. Each sample carries its own MCU timestamp.

use core::cell::RefCell;

use defmt::{error, info, warn};
use embassy_stm32::gpio::Output;
use embassy_sync::blocking_mutex::{Mutex, raw::CriticalSectionRawMutex};
use embassy_time::{Duration, Instant, Timer};
use zerocopy::{Immutable, IntoBytes, KnownLayout};

use crate::{
    log_limit::LogLimit,
    magcal::{self, MagCal},
    soft_i2c::{self, SoftI2c},
};

// ---------------------------------------------------------------- device constants
const ADDR: u8 = 0x2c;
const CHIP_ID_VALUE: u8 = 0x80;
// other chips sold on "GY-271" boards, only probed for a helpful error
const QMC5883L_ADDR: u8 = 0x0d;
const HMC5883L_ADDR: u8 = 0x1e;

const REG_CHIP_ID: u8 = 0x00;
const REG_DATA_X_L: u8 = 0x01; // X L, X H, Y L, Y H, Z L, Z H
const REG_STATUS: u8 = 0x09;
const REG_CONTROL_1: u8 = 0x0a;
const REG_CONTROL_2: u8 = 0x0b;

const STATUS_DRDY: u8 = 1 << 0;
const STATUS_OVFL: u8 = 1 << 1; // some axis out of range
const CONTROL_2_SOFT_RST: u8 = 1 << 7;
const CONTROL_1_MODE_SINGLE: u8 = 0b10; // one measurement, then back to suspend
const CONTROL_1_MODE_SUSPEND: u8 = 0b00;

// ---------------------------------------------------------------- configuration
pub const SAMPLE_RATE_HZ: u16 = 50; // set by the MCU timer, the chip's ODR setting is unused
const RNG: u8 = 2; // 0:±30 1:±12 2:±8 3:±2 G (earth field is ~0.5 G, ±8 G leaves room near steel)
const OSR1: u8 = 0; // oversampling 0:8 1:4 2:2 3:1, more = less noise, longer measurement
const OSR2: u8 = 0; // extra filter depth 0:1 1:2 2:4 3:8
const SET_RESET: u8 = 0; // 0: set and reset on (offset removal)

const CONTROL_1_SINGLE: u8 = (OSR2 << 6) | (OSR1 << 4) | CONTROL_1_MODE_SINGLE;

/// Settings that change what the raw values mean. A saved calibration is only valid for these.
/// (Register 0x29, which the datasheet examples set to 0x06, is never written: tested, it flips Y
/// and Z. Without it the chip keeps its default axes, which have the same handedness. Not
/// writing it needs no check; calibrations saved while it was written have other settings.)
pub const SETTINGS: u32 =
    RNG as u32 | (OSR1 as u32) << 4 | (OSR2 as u32) << 8 | (SET_RESET as u32) << 12;

/// by range code; checked on the chip: same field read 807 : 2011 : 3009 : 12083 LSB
const LSB_PER_GAUSS_BY_RNG: [u16; 4] = [1000, 2500, 3750, 15000];
pub const LSB_PER_GAUSS: u16 = LSB_PER_GAUSS_BY_RNG[RNG as usize];

// Soft reset takes longer than the 10 ms the datasheet examples wait: writes 10 ms after it were
// lost (tested: range stayed at the ±30 G default, data 3.75x too small, no error anywhere).
const RESET_WAIT: Duration = Duration::from_millis(100);
// Boot check that the range really is RNG: the same field at ±30 G and at RNG must read in the
// ratio of their LSB/G, within this many percent.
const RANGE_CHECK_REF: u8 = 0; // ±30 G, the reset default
const RANGE_CHECK_TOLERANCE_PCT: u64 = 15;

const PERIOD: Duration = Duration::from_micros(1_000_000 / SAMPLE_RATE_HZ as u64);
// Start -> middle of the measurement, for timestamps. The result is stored ~2 ms after the start
// with the settings above (measured: reads at <= 1.25 ms got the previous result, >= 2 ms the new
// one). Only matters for timestamps: the read comes a whole period after the start.
const MID_OFFSET: Duration = Duration::from_micros(1000);
const RING_LEN: usize = 32; // ~0.6 s at 50 Hz
pub const MAX_BATCH: usize = 16;

// Real readings always have some noise. This many identical ones in a row = the chip stopped
// measuring and we keep reading its last result.
const STALE_SAMPLES: u32 = 25; // 0.5 s

// ---------------------------------------------------------------- public types
pub const FLAG_GAP_BEFORE: u16 = 1 << 0; // samples lost right before this one
pub const FLAG_OVERFLOW: u16 = 1 << 1; // some axis out of range, values not trustworthy
pub const FLAG_DISTURBED: u16 = 1 << 2; // far from the calibration: something magnetic nearby

#[derive(Clone, Copy, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct Sample {
    /// MCU time of the middle of the measurement
    pub t_us: u64,
    pub field: [i16; 3],
    pub flags: u16,
}

impl Sample {
    pub const ZERO: Sample = Sample {
        t_us: 0,
        field: [0; 3],
        flags: 0,
    };
}

#[derive(defmt::Format, Debug)]
pub enum InitError {
    I2c(soft_i2c::Error),
    /// nothing at 0x2c; tells which other magnetometer answered instead, if any
    NotFound {
        qmc5883l: bool,
        hmc5883l: bool,
    },
    WrongDevice(u8),
    /// a started measurement was not done a whole period later
    NoData,
    /// a register read back something else than was just written
    RegisterMismatch {
        reg: u8,
        wrote: u8,
        read: u8,
    },
    /// the field at range RNG vs at ±30 G was this % of the expected ratio: range not set
    RangeCheckFailed {
        percent: u64,
    },
}

impl From<soft_i2c::Error> for InitError {
    fn from(e: soft_i2c::Error) -> Self {
        InitError::I2c(e)
    }
}

pub struct Batch {
    pub n: usize,
    /// cumulative samples lost (slots skipped because the task ran late, or the ring full)
    pub lost: u16,
    /// cumulative I2C errors, measurements not done in time, frozen-data alarms, EEPROM write failures
    pub errors: u16,
}

// ---------------------------------------------------------------- shared ring
struct Shared {
    ring: [Sample; RING_LEN],
    head: usize,
    len: usize,
    pending_gap: bool,
    lost: u16,
    errors: u16,
}

static SHARED: Mutex<CriticalSectionRawMutex, RefCell<Shared>> = Mutex::new(RefCell::new(Shared {
    ring: [Sample::ZERO; RING_LEN],
    head: 0,
    len: 0,
    pending_gap: false,
    lost: 0,
    errors: 0,
}));

impl Shared {
    fn push(&mut self, mut sample: Sample) {
        if self.pending_gap {
            sample.flags |= FLAG_GAP_BEFORE;
            self.pending_gap = false;
        }
        if self.len == RING_LEN {
            self.head = (self.head + 1) % RING_LEN;
            self.len -= 1;
            self.lost = self.lost.wrapping_add(1);
            let h = self.head;
            self.ring[h].flags |= FLAG_GAP_BEFORE;
        }
        let tail = (self.head + self.len) % RING_LEN;
        self.ring[tail] = sample;
        self.len += 1;
    }

    fn error(&mut self) {
        self.errors = self.errors.wrapping_add(1);
        self.pending_gap = true;
    }
}

/// Latest calibration state, updated once a second.
static CAL_REPORT: Mutex<CriticalSectionRawMutex, core::cell::Cell<Option<magcal::Report>>> =
    Mutex::new(core::cell::Cell::new(None));

pub fn cal_report() -> Option<magcal::Report> {
    CAL_REPORT.lock(|c| c.get())
}

static CAL_SAVE_REQUEST: Mutex<CriticalSectionRawMutex, core::cell::Cell<bool>> =
    Mutex::new(core::cell::Cell::new(false));

/// Save the calibration in use to EEPROM within a second (only if it is confirmed; see
/// `cal_report().unsaved`). Blocks everything for ~50 ms when it happens.
pub fn request_cal_save() {
    CAL_SAVE_REQUEST.lock(|c| c.set(true));
}

/// Move up to `out.len()` samples from the ring into `out`, oldest first.
pub fn take_batch(out: &mut [Sample]) -> Batch {
    SHARED.lock(|cell| {
        let mut s = cell.borrow_mut();
        let mut n = 0;
        while n < out.len() && s.len > 0 {
            out[n] = s.ring[s.head];
            s.head = (s.head + 1) % RING_LEN;
            s.len -= 1;
            n += 1;
        }
        Batch {
            n,
            lost: s.lost,
            errors: s.errors,
        }
    })
}

/// Drop everything buffered so far, see `mpu6050::discard_backlog`.
pub fn discard_backlog() {
    SHARED.lock(|c| {
        let mut s = c.borrow_mut();
        s.head = 0;
        s.len = 0;
        s.pending_gap = false;
        s.lost = 0;
    });
}

pub fn isqrt(n: u64) -> u64 {
    let mut n = n;
    let mut x = 0u64;
    let mut bit = 1u64 << 62;
    while bit > n {
        bit >>= 2;
    }
    while bit != 0 {
        if n >= x + bit {
            n -= x + bit;
            x = (x >> 1) + bit;
        } else {
            x >>= 1;
        }
        bit >>= 2;
    }
    x
}

// ---------------------------------------------------------------- driver
pub struct Qmc5883p {
    i2c: SoftI2c<'static>,
    // The board is powered from these two GPIOs; dropping them would cut its power.
    _vcc: Output<'static>,
    _gnd: Output<'static>,
    /// when the measurement now in the chip was started
    started: Instant,
    last_field: [i16; 3],
    /// how many samples in a row had exactly `last_field`
    same_count: u32,
    log: LogLimit,
    cal: MagCal,
    /// second of the last calibration tick
    cal_tick_s: u32,
}

impl Qmc5883p {
    /// `vcc` and `gnd` start low, so the board is off until here.
    /// Returns with the first measurement running.
    pub async fn init(
        mut i2c: SoftI2c<'static>,
        mut vcc: Output<'static>,
        gnd: Output<'static>,
    ) -> Result<Self, InitError> {
        vcc.set_low();
        Timer::after_millis(50).await;
        vcc.set_high();
        Timer::after_millis(20).await; // board LDO + chip power-on

        i2c.recover();

        let mut this = Self {
            i2c,
            _vcc: vcc,
            _gnd: gnd,
            started: Instant::now(),
            last_field: [0; 3],
            same_count: 0,
            log: LogLimit::new(),
            cal: MagCal::new(LSB_PER_GAUSS, magcal::load(SETTINGS).await),
            cal_tick_s: 0,
        };

        let id = match this.read_reg(REG_CHIP_ID) {
            Ok(id) => id,
            Err(soft_i2c::Error::Nack) => {
                let mut b = [0u8; 1];
                let qmc5883l = this.i2c.write_read(QMC5883L_ADDR, &[0x0d], &mut b).is_ok();
                let hmc5883l = this.i2c.write_read(HMC5883L_ADDR, &[0x0a], &mut b).is_ok();
                return Err(InitError::NotFound { qmc5883l, hmc5883l });
            }
            Err(e) => return Err(e.into()),
        };
        if id != CHIP_ID_VALUE {
            return Err(InitError::WrongDevice(id));
        }

        this.write_reg(REG_CONTROL_2, CONTROL_2_SOFT_RST)?;
        Timer::after(RESET_WAIT).await;
        let size_ref = this.field_size(RANGE_CHECK_REF).await?;
        let size = this.field_size(RNG).await?;
        // size / size_ref vs LSB_PER_GAUSS / LSB_PER_GAUSS_BY_RNG[RANGE_CHECK_REF], in percent
        let percent = size * 100 * LSB_PER_GAUSS_BY_RNG[RANGE_CHECK_REF as usize] as u64
            / (size_ref.max(1) * LSB_PER_GAUSS as u64);
        info!(
            "QMC5883P range check: {} LSB at ±30 G, {} LSB at ours: {}% of the expected ratio",
            size_ref, size, percent
        );
        if percent.abs_diff(100) > RANGE_CHECK_TOLERANCE_PCT {
            return Err(InitError::RangeCheckFailed { percent });
        }

        // one measurement must work end to end, or fail now
        this.start_measurement()?;
        Timer::at(this.started + PERIOD).await;
        if this.read_result()?.is_none() {
            return Err(InitError::NoData);
        }
        this.start_measurement()?;

        info!(
            "QMC5883P ready: {} Hz, {} LSB/G",
            SAMPLE_RATE_HZ, LSB_PER_GAUSS
        );

        Ok(this)
    }

    fn write_reg(&mut self, reg: u8, val: u8) -> Result<(), soft_i2c::Error> {
        self.i2c.write(ADDR, &[reg, val])
    }

    /// Write, then read back.
    fn write_checked(&mut self, reg: u8, val: u8) -> Result<(), InitError> {
        self.write_reg(reg, val)?;
        let read = self.read_reg(reg)?;
        if read != val {
            return Err(InitError::RegisterMismatch {
                reg,
                wrote: val,
                read,
            });
        }
        Ok(())
    }

    /// Set range `rng`, return the size of the field in raw LSB.
    async fn field_size(&mut self, rng: u8) -> Result<u64, InitError> {
        self.write_checked(REG_CONTROL_2, (rng << 2) | SET_RESET)?;
        let f = self.field().await?;
        Ok(isqrt(
            (0..3).map(|i| (f[i] as i64 * f[i] as i64) as u64).sum(),
        ))
    }

    /// Raw field at the current settings. Two measurements, the second counts.
    async fn field(&mut self) -> Result<[i16; 3], InitError> {
        let mut f = [0; 3];
        for _ in 0..2 {
            self.start_measurement()?;
            Timer::at(self.started + PERIOD).await;
            let (_, b) = self.read_result()?.ok_or(InitError::NoData)?;
            f = core::array::from_fn(|i| i16::from_le_bytes([b[2 * i], b[2 * i + 1]]));
        }
        Ok(f)
    }

    fn read_reg(&mut self, reg: u8) -> Result<u8, soft_i2c::Error> {
        let mut b = [0u8; 1];
        self.i2c.write_read(ADDR, &[reg], &mut b)?;
        Ok(b[0])
    }

    /// Writing "single" again while the mode already reads "single" does not start a new
    /// measurement (tested: the data froze for seconds), so go through suspend first.
    fn start_measurement(&mut self) -> Result<(), soft_i2c::Error> {
        self.write_reg(REG_CONTROL_1, CONTROL_1_MODE_SUSPEND)?;
        self.write_reg(REG_CONTROL_1, CONTROL_1_SINGLE)?;
        self.started = Instant::now();
        Ok(())
    }

    /// Result of the measurement started at `self.started`: (status, raw data), None if the
    /// chip doesn't say it's done.
    fn read_result(&mut self) -> Result<Option<(u8, [u8; 6])>, soft_i2c::Error> {
        let status = self.read_reg(REG_STATUS)?;
        if status & STATUS_DRDY == 0 {
            return Ok(None);
        }
        let mut data = [0u8; 6];
        self.i2c.write_read(ADDR, &[REG_DATA_X_L], &mut data)?;
        Ok(Some((status, data)))
    }

    pub async fn run(&mut self) -> ! {
        let mut next = self.started + PERIOD;
        loop {
            Timer::at(next).await;
            // stalled past whole periods: those slots are gone (the result waiting in the chip
            // is still good, its timestamp comes from its own start)
            let behind = Instant::now().saturating_duration_since(next);
            let skipped = behind.as_micros() / PERIOD.as_micros();
            if skipped > 0 {
                next += PERIOD * skipped as u32;
                SHARED.lock(|c| {
                    let mut s = c.borrow_mut();
                    s.lost = s.lost.wrapping_add(skipped as u16);
                    s.pending_gap = true;
                });
            }
            next += PERIOD;

            let t_us = (self.started + MID_OFFSET).as_micros();
            let result = self.read_result();
            // next one right away, whatever this one gave
            let started = self.start_measurement();

            let (status, b) = match result {
                Ok(Some(x)) => x,
                Ok(None) => {
                    SHARED.lock(|c| c.borrow_mut().error());
                    if self.log.ready() {
                        warn!(
                            "QMC5883P: measurement not done after {} ms",
                            PERIOD.as_millis()
                        );
                    }
                    continue;
                }
                Err(e) => {
                    SHARED.lock(|c| c.borrow_mut().error());
                    if self.log.ready() {
                        warn!("QMC5883P I2C error: {}", e);
                    }
                    self.i2c.recover();
                    let _ = self.start_measurement();
                    continue;
                }
            };
            if let Err(e) = started {
                SHARED.lock(|c| c.borrow_mut().error());
                if self.log.ready() {
                    warn!("QMC5883P I2C error starting a measurement: {}", e);
                }
                self.i2c.recover();
                let _ = self.start_measurement();
            }

            let v = |i: usize| i16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
            let field = [v(0), v(1), v(2)];

            let mut flags = 0;
            if status & STATUS_OVFL != 0 {
                flags |= FLAG_OVERFLOW;
            }

            if field == self.last_field {
                self.same_count += 1;
                if self.same_count % STALE_SAMPLES == 0 {
                    SHARED.lock(|c| c.borrow_mut().error());
                }
                if self.same_count >= STALE_SAMPLES && self.log.ready() {
                    warn!(
                        "QMC5883P: data frozen at {} for {} samples, chip not measuring",
                        field, self.same_count
                    );
                }
            } else {
                self.same_count = 0;
                self.last_field = field;
            }

            let now_s = Instant::now().as_secs() as u32;
            // frozen data says nothing about the field
            if self.same_count < STALE_SAMPLES && self.cal.update(field, now_s) {
                flags |= FLAG_DISTURBED;
            }

            let sample = Sample { t_us, field, flags };
            SHARED.lock(|c| c.borrow_mut().push(sample));

            if now_s != self.cal_tick_s {
                self.cal_tick_s = now_s;
                if CAL_SAVE_REQUEST.lock(|c| c.replace(false)) {
                    self.cal.request_save();
                }
                if let Some(cal) = self.cal.tick(now_s) {
                    // ~50 ms, so the next slots are counted as lost
                    match magcal::save(SETTINGS, &cal).await {
                        Ok(()) => info!(
                            "magcal: saved to EEPROM: center {} LSB, radius {} LSB",
                            cal.center, cal.radius
                        ),
                        Err(e) => {
                            SHARED.lock(|c| c.borrow_mut().error());
                            error!("magcal: EEPROM write failed: {}", e);
                        }
                    }
                }
                let report = self.cal.report();
                CAL_REPORT.lock(|c| c.set(Some(report)));
            }
        }
    }
}

#[embassy_executor::task]
pub async fn qmc5883p_task(mut mag: Qmc5883p) -> ! {
    mag.run().await
}
