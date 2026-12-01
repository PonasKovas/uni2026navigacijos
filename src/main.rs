#![no_std]
#![no_main]

use crate::{
    fault::Sensor,
    mpu6050::{
        ACCEL_LSB_PER_G, GYRO_LSB_PER_DPS_X10, MAX_BATCH, Mpu6050, SAMPLE_RATE_HZ, Sample,
        discard_backlog, mpu6050_task, take_batch,
    },
    log_limit::LogLimit,
    qmc5883p::{Qmc5883p, qmc5883p_task},
    soft_i2c::SoftI2c,
    vl53l5cx::{N_TARGETS, Vl53l5cx, Zones},
};
use defmt::{error, info, unwrap, warn};
use embassy_executor::Spawner;
use embassy_stm32::{
    Config, bind_interrupts,
    exti::ExtiInput,
    gpio::{Level, Output, OutputOpenDrain, OutputType, Pull, Speed},
    i2c::{self, I2c},
    interrupt::typelevel::EXTI4_15,
    peripherals::{DMA1_CH2, DMA1_CH3, DMA1_CH6, DMA1_CH7, I2C3, TIM2, USART2},
    rcc::{Pll, PllDiv, PllMul, PllSource, Sysclk},
    time::{Hertz, khz},
    timer::{
        low_level::CountingMode,
        simple_pwm::{PwmPin, SimplePwm},
    },
    usart::{RingBufferedUartRx, Uart},
};
use embassy_time::{Duration, Timer, block_for, with_timeout};
use static_cell::ConstStaticCell;
use zerocopy::{Immutable, IntoBytes, KnownLayout};

use {defmt_rtt as _, panic_probe as _};

mod accelcal;
mod eeprom;
mod fault;
mod log_limit;
mod magcal;
mod mpu6050;
mod qmc5883p;
mod soft_i2c;
mod vl53l5cx;

// On the L0 the DMA channels and EXTI lines share interrupts in groups.
bind_interrupts!(struct Irqs {
    USART2 => embassy_stm32::usart::InterruptHandler<USART2>;
    DMA1_CHANNEL4_5_6_7 => embassy_stm32::dma::InterruptHandler<DMA1_CH6>, embassy_stm32::dma::InterruptHandler<DMA1_CH7>;

    EXTI4_15 => vl53l5cx::IntTimestamp, embassy_stm32::exti::InterruptHandler<EXTI4_15>;

    I2C3 => embassy_stm32::i2c::EventInterruptHandler<I2C3>, embassy_stm32::i2c::ErrorInterruptHandler<I2C3>;
    DMA1_CHANNEL2_3 => embassy_stm32::dma::InterruptHandler<DMA1_CH2>, embassy_stm32::dma::InterruptHandler<DMA1_CH3>;
});

// ------------------------------------------------------------------ wire format
//
// One packet per request byte (0x23). All little-endian. Other commands, no reply (the next
// packets show the effect); each saves to EEPROM, which blocks everything for ~50 ms:
//   'S' (0x53): save the magnetometer calibration in use (only done when it is confirmed)
//   'A' (0x41) + accelcal::UPLOAD_LEN bytes: store this accelerometer calibration, see accelcal.rs
//
//   Header (128 B) | zones: 64 x 2 targets x i16 (256 B)
//   | n_imu x Sample (14 B: ax ay az gx gy gz temp, i16)
//   | n_mag x MagSample (16 B: t_us u64, x y z i16, flags u16) | crc32 (4 B)
//
// crc32 = zlib/IEEE CRC-32 over everything before it (Python: zlib.crc32(pkt[:-4])).
// Python header format: "<4sIQQIHHHHHHHHHHHHHH3hHHHBBBBHBB3f9ff"
//
// imu_t_us is the estimated MCU time of the LAST imu sample; sample i is at
// imu_t_us - (n_imu - 1 - i) / imu_rate_hz. The MPU's clock is not the MCU's clock, so the
// host should fit the true rate over a long window from (imu_seq0 + n_imu, imu_t_us) pairs.
// vl53_t_us is the MCU time of the VL53 data-ready edge (imu_t_us is normally <= one IMU
// period before it).
// temp is the MPU die temperature: °C = temp / 340 + 36.53. Gyro is raw, the host finds its bias.
// Each mag sample has its own MCU timestamp, see qmc5883p::FLAG_* for its flags.
// mag_cal_*: the magnetometer calibration in use and how the running fit is doing, see magcal.rs.
// Raw mag samples are NOT corrected; field = (raw - mag_cal_center) (hard iron only).
// accel_cal_*: the accelerometer calibration stored on the MCU (all 0 if none). Raw accel
// samples are NOT corrected: a = inverse @ (raw / accel_lsb_per_g - offset), in g.

const REQ_BYTE: u8 = 0x23;
const SAVE_MAG_CAL_BYTE: u8 = 0x53;
const ACCEL_CAL_BYTE: u8 = 0x41;
const UPLOAD_TIMEOUT: Duration = Duration::from_millis(500); // the rest of an 'A' upload

// A ToF read failing once (an I2C glitch) costs a frame. This many in a row: the sensor is in a bad
// state (seen: NACKs creeping in for minutes, then nothing until a power cycle), so re-init it.
const TOF_REINIT_AFTER: u32 = 5;

// Received bytes land here by DMA all the time, so an upload arriving while the main loop is
// busy with a ToF frame is not lost.
static UART_RX_BUF: ConstStaticCell<[u8; 256]> = ConstStaticCell::new([0; 256]);

const FLAG_IMU_GAP_BEFORE: u16 = 1 << 0; // data lost right before the first IMU sample: don't integrate across it
const FLAG_IMU_CLIPPED: u16 = 1 << 1; // an axis hit full scale in this batch
const FLAG_IMU_BACKLOG: u16 = 1 << 2; // more samples are waiting, next packet continues

#[derive(IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
struct Header {
    magic: [u8; 4], // b"NAV4"
    vl53_seq: u32,
    vl53_t_us: u64,
    imu_t_us: u64,
    imu_seq0: u32, // absolute index of the first IMU sample; must equal previous seq0 + n unless FLAG_IMU_GAP_BEFORE
    imu_lost: u16, // cumulative, wraps: dropped because the MCU ring was full
    n_imu: u16,
    flags: u16,
    imu_rate_hz: u16,
    imu_resets: u16, // cumulative MPU FIFO overflow resets
    imu_errors: u16, // cumulative MPU I2C errors
    accel_lsb_per_g: u16,
    gyro_lsb_per_dps_x10: u16, // LSB/dps * 10
    imu_misaligned: u16, // cumulative MPU FIFO resets after a frame failed the alignment check
    n_mag: u16,
    mag_rate_hz: u16,
    mag_lsb_per_gauss: u16,
    mag_lost: u16,          // cumulative: overwritten in the chip or dropped from the MCU ring
    mag_errors: u16,        // cumulative mag I2C errors and no-data timeouts
    mag_cal_center: [i16; 3], // LSB; all 0 while not calibrated
    mag_cal_radius: u16,      // LSB, the field strength the calibration expects
    mag_cal_sigma: u16,       // LSB, center uncertainty of the running fit, 0xffff = no fit yet
    _reserved: u16,           // was the residual check (removed); keeps the layout of recordings
    mag_cal_status: u8,       // 0 not calibrated, 1 loaded from EEPROM, 2 confirmed by this run's fit
    mag_cal_flags: u8,        // bit 0: differs from the EEPROM copy (send 'S' to save)
    mag_cal_bins: u8,         // direction bins in the running fit, of 54
    mag_cal_faces: u8,        // bit i: cube face i (+X -X +Y -Y +Z -Z) has enough bins
    tof_errors: u16,          // cumulative failed ToF reads (the frame is skipped)
    accel_cal_status: u8,     // 0 no calibration on the MCU, 1 stored
    tof_reinits: u8,          // cumulative, wraps: ToF power-cycled and re-initialised after failed reads
    accel_cal_offset: [f32; 3],
    accel_cal_inverse: [f32; 9], // row-major
    accel_cal_temp_c: f32,       // sensor temperature when the calibration was made
}

const HEADER_LEN: usize = size_of::<Header>();
const ZONES_LEN: usize = size_of::<Zones>();
const CRC_LEN: usize = 4;
const MAX_PACKET_LEN: usize = HEADER_LEN
    + ZONES_LEN
    + MAX_BATCH * size_of::<Sample>()
    + qmc5883p::MAX_BATCH * size_of::<qmc5883p::Sample>()
    + CRC_LEN;
const _: () = assert!(HEADER_LEN == 128);

const fn make_crc_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}
static CRC_TABLE: [u32; 256] = make_crc_table();

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = CRC_TABLE[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

#[embassy_executor::main]
async fn main(spawner: Spawner) {
    let mut config = Config::default();
    // setup clock to be 32MHz, the L0 maximum (16MHz HSI, PLL x4 / 2)
    config.rcc.hsi = true;
    config.rcc.msi = None;
    config.rcc.sys = Sysclk::PLL1_R; // 32MHz
    config.rcc.pll = Some(Pll {
        source: PllSource::HSI,
        mul: PllMul::MUL4,
        div: PllDiv::DIV2,
    });

    let mut p = embassy_stm32::init(config);

    // Pins are for the NUCLEO-L073RZ, Arduino header names in comments. One header per sensor:
    //   A0-A4  magnetometer, plugged in directly  VCC GND SCL SDA (DRDY unused)
    //   D4-D7  IMU                                INT=D4 SDA=D5 SCL=D7
    //   D9-D15 ToF                                PWR_EN=D9 I2C_RST=D10 LPn=D11 INT=D12 SDA=D14 SCL=D15
    // D0/D1 (PA3/PA2) are the ST-LINK virtual COM port, D13 (PA5) the user LED.

    //////////////////////
    // PERIPHERALS SETUP

    info!("Hello");

    let led_pwm = SimplePwm::new(
        p.TIM2,
        Some(PwmPin::new(p.PA5, OutputType::PushPull)), // D13, green user LED LD2
        None,
        None,
        None,
        Hertz(1000),
        CountingMode::EdgeAlignedUp,
    );

    unwrap!(spawner.spawn(led_task(led_pwm)));

    // first, so a sensor fault can be reported over it
    let mut uart_config = embassy_stm32::usart::Config::default();
    uart_config.baudrate = 921_600;
    let uart = unwrap!(Uart::new(
        p.USART2,
        p.PA3, // D0
        p.PA2, // D1
        p.DMA1_CH7,
        p.DMA1_CH6,
        Irqs,
        uart_config,
    ));
    let (mut tx, rx) = uart.split();
    let mut rx = rx.into_ring_buffered(UART_RX_BUF.take());
    rx.start_uart(); // receive from now on, not only from the first read after the sensor setup

    // both calibrations (magnetometer, accelerometer) live in the MCU's data EEPROM
    eeprom::init(embassy_stm32::flash::Flash::new_blocking(p.FLASH)).await;
    accelcal::load(mpu6050::ACCEL_SETTINGS).await;

    // First: its firmware upload blocks the CPU for ~2.8 s, which would overflow the IMU's FIFO
    // and skip ~140 magnetometer slots if those were already running.
    let mut vl53l5cx = {
        let int = ExtiInput::new(
            p.PA6, // D12
            p.EXTI6,
            Pull::Up,
            Irqs,
        );
        // everything starts low: the sensor stays unpowered until init() runs the power-up sequence
        let i2c_rst = Output::new(
            p.PB6, // D10
            Level::Low,
            Speed::Low,
        );
        let lpn = Output::new(
            p.PA7, // D11
            Level::Low,
            Speed::Low,
        );
        let pwr_en = Output::new(
            p.PC7, // D9
            Level::Low,
            Speed::Low,
        );
        let mut i2c_conf = i2c::Config::default();
        i2c_conf.frequency = khz(400);
        i2c_conf.gpio_speed = Speed::High;
        i2c_conf.sda_pullup = false;
        i2c_conf.scl_pullup = false;
        i2c_conf.timeout = Duration::from_millis(10_000);
        let i2c = I2c::new_blocking(
            p.I2C1, p.PB8, // D15
            p.PB9, // D14
            i2c_conf,
        );

        match Vl53l5cx::init(int, i2c_rst, lpn, pwr_en, i2c).await {
            Ok(tof) => tof,
            Err(e) => fault::halt(Sensor::Tof, &mut tx, &mut rx, format_args!("{:?}", e)).await,
        }
    };

    // The board plugs straight into A0-A4 (its VCC GND SCL SDA DRDY pins in A0 A1 A2 A3 A4).
    // It runs from two GPIOs, and on bit-banged I2C since A2/A3 aren't I2C pins. Its DRDY pin is
    // dead with the QMC5883P (tested: never toggles); the driver paces measurements itself.
    let mag = {
        let vcc = Output::new(p.PA0, Level::Low, Speed::Low); // A0
        let gnd = Output::new(p.PA1, Level::Low, Speed::Low); // A1
        let scl = OutputOpenDrain::new_pull(p.PA4, Level::High, Speed::Low, Pull::Up); // A2
        let sda = OutputOpenDrain::new_pull(p.PB0, Level::High, Speed::Low, Pull::Up); // A3
        match Qmc5883p::init(SoftI2c::new(scl, sda), vcc, gnd).await {
            Ok(mag) => mag,
            Err(e) => fault::halt(Sensor::Mag, &mut tx, &mut rx, format_args!("{:?}", e)).await,
        }
    };
    unwrap!(spawner.spawn(qmc5883p_task(mag)));

    let imu = {
        let int = ExtiInput::new(
            p.PB5, // D4, MPU INT: push-pull, active high
            p.EXTI5,
            Pull::Down, // a missing wire reads low instead of floating
            Irqs,
        );

        // an MCU reset in the middle of a read leaves the MPU holding SDA low (it still waits for
        // the rest of its byte), and every I2C start then fails with "arbitration lost"
        i2c_unstick(
            OutputOpenDrain::new(p.PA8.reborrow(), Level::High, Speed::Low),
            OutputOpenDrain::new(p.PB4.reborrow(), Level::High, Speed::Low),
        );

        // 100 kHz and slow edges: at 400 kHz with fast edges reads sometimes went bad
        // mid-transfer (constant 0xfe/0xff). IMU traffic is ~50 kbit/s, so 100 kHz is enough.
        let mut i2c_conf = i2c::Config::default();
        i2c_conf.frequency = khz(100);
        i2c_conf.gpio_speed = Speed::Low;
        i2c_conf.sda_pullup = false;
        i2c_conf.scl_pullup = false;
        // above the ~50 ms an EEPROM save stalls the CPU (seen: a timeout right after one)
        i2c_conf.timeout = Duration::from_millis(150);
        let i2c = I2c::new(
            p.I2C3, p.PA8, // D7
            p.PB4, // D5
            p.DMA1_CH2, p.DMA1_CH3, Irqs, i2c_conf,
        );

        match Mpu6050::init(i2c, int).await {
            Ok(imu) => imu,
            Err(e) => fault::halt(Sensor::Imu, &mut tx, &mut rx, format_args!("{:?}", e)).await,
        }
    };
    unwrap!(spawner.spawn(mpu6050_task(imu)));


    let mut zones: Zones = [[0; N_TARGETS]; 64];
    let mut samples = [Sample::ZERO; MAX_BATCH];
    let mut mag_samples = [qmc5883p::Sample::ZERO; qmc5883p::MAX_BATCH];
    let mut packet = [0u8; MAX_PACKET_LEN];
    let mut vl53_seq: u32 = 0;
    let mut first_request = true;
    let mut tof_errors: u16 = 0;
    let mut tof_reinits: u8 = 0;
    // re-initialised, and no good frame since: another run of failures means it is really dead
    let mut tof_on_probation = false;
    let mut tof_log = LogLimit::new();
    let mut uart_log = LogLimit::new();

    info!("ready");

    loop {
        // wait for a request, handling other commands meanwhile
        loop {
            let mut b = [0u8; 1];
            match rx.read(&mut b).await {
                Ok(_) if b[0] == REQ_BYTE => break,
                Ok(_) if b[0] == SAVE_MAG_CAL_BYTE => {
                    info!("UART: magnetometer calibration save requested");
                    qmc5883p::request_cal_save();
                }
                Ok(_) if b[0] == ACCEL_CAL_BYTE => receive_accel_cal(&mut rx).await,
                Ok(_) => {
                    if uart_log.ready() {
                        warn!("UART unknown command byte: 0x{:x}", b[0]);
                    }
                }
                Err(e) => {
                    if uart_log.ready() {
                        warn!("UART rx error: {}", e);
                    }
                }
            }
        }

        // samples taken while nobody was listening are not a loss
        if first_request {
            discard_backlog();
            qmc5883p::discard_backlog();
            first_request = false;
        }

        // A failed read costs one frame. A run of them: power-cycle and re-init the sensor (~3 s,
        // the IMU FIFO overflows and ~140 mag slots are skipped meanwhile, all flagged as gaps).
        // Fatal if the re-init fails, or if the sensor fails again before one good frame.
        let mut failed = 0;
        let vl53_t = loop {
            match vl53l5cx.next_frame(&mut zones).await {
                Ok(t) => {
                    tof_on_probation = false;
                    break t;
                }
                Err(e) => {
                    failed += 1;
                    tof_errors = tof_errors.wrapping_add(1);
                    if tof_log.ready() {
                        warn!("VL53L5CX read failed ({} so far): {}", tof_errors, e);
                    }
                    if failed < TOF_REINIT_AFTER {
                        continue;
                    }
                    if tof_on_probation {
                        let details = format_args!(
                            "{} reads in a row failed right after a re-init, last: {:?}",
                            failed, e
                        );
                        fault::halt(Sensor::Tof, &mut tx, &mut rx, details).await;
                    }
                    warn!("VL53L5CX: {} reads in a row failed, power-cycling and re-initialising", failed);
                    if let Err(e) = vl53l5cx.reinit().await {
                        let details = format_args!("re-init after {} failed reads failed: {:?}", failed, e);
                        fault::halt(Sensor::Tof, &mut tx, &mut rx, details).await;
                    }
                    tof_reinits = tof_reinits.wrapping_add(1);
                    tof_on_probation = true;
                    failed = 0;
                    info!("VL53L5CX re-initialised ({} so far)", tof_reinits);
                }
            }
        };

        // The VL53 readout blocks the executor right after its data-ready edge, so the ring
        // holds IMU data up to ~that edge. Anything newer goes out in the next packet.
        let batch = take_batch(&mut samples);
        let n = batch.n;
        let mag_batch = qmc5883p::take_batch(&mut mag_samples);
        let report = qmc5883p::cal_report();
        let cal = report.and_then(|r| r.cal);
        let accel_cal = accelcal::current();

        let mut flags = 0u16;
        // the IMU driver already logged the cause of a gap
        if batch.gap_before {
            flags |= FLAG_IMU_GAP_BEFORE;
        }
        if batch.clipped {
            flags |= FLAG_IMU_CLIPPED;
        }
        if batch.backlog {
            flags |= FLAG_IMU_BACKLOG;
        }

        let header = Header {
            magic: *b"NAV4",
            vl53_seq,
            vl53_t_us: vl53_t.as_micros(),
            imu_t_us: batch.t_us,
            imu_seq0: batch.seq0,
            imu_lost: batch.lost as u16,
            n_imu: n as u16,
            flags,
            imu_rate_hz: SAMPLE_RATE_HZ,
            imu_resets: batch.resets,
            imu_errors: batch.errors,
            accel_lsb_per_g: ACCEL_LSB_PER_G,
            gyro_lsb_per_dps_x10: GYRO_LSB_PER_DPS_X10,
            imu_misaligned: batch.misaligned,
            n_mag: mag_batch.n as u16,
            mag_rate_hz: qmc5883p::SAMPLE_RATE_HZ,
            mag_lsb_per_gauss: qmc5883p::LSB_PER_GAUSS,
            mag_lost: mag_batch.lost,
            mag_errors: mag_batch.errors,
            mag_cal_center: cal.map_or([0; 3], |c| c.center.map(|v| v as i16)),
            mag_cal_radius: cal.map_or(0, |c| c.radius as u16),
            mag_cal_sigma: report.and_then(|r| r.fit_sigma).map_or(u16::MAX, sat_u16),
            _reserved: 0,
            mag_cal_status: report.map_or(0, |r| r.status as u8),
            mag_cal_flags: report.is_some_and(|r| r.unsaved) as u8,
            mag_cal_bins: report.map_or(0, |r| r.bins),
            mag_cal_faces: report.map_or(0, |r| r.faces_covered),
            tof_errors,
            accel_cal_status: accel_cal.is_some() as u8,
            tof_reinits,
            accel_cal_offset: accel_cal.map_or([0.0; 3], |c| c.offset),
            accel_cal_inverse: accel_cal.map_or([0.0; 9], |c| c.inverse),
            accel_cal_temp_c: accel_cal.map_or(0.0, |c| c.temp_c),
        };

        let mut off = 0;
        packet[off..off + HEADER_LEN].copy_from_slice(header.as_bytes());
        off += HEADER_LEN;
        packet[off..off + ZONES_LEN].copy_from_slice(zones.as_bytes());
        off += ZONES_LEN;
        let imu_bytes = samples[..n].as_bytes();
        packet[off..off + imu_bytes.len()].copy_from_slice(imu_bytes);
        off += imu_bytes.len();
        let mag_bytes = mag_samples[..mag_batch.n].as_bytes();
        packet[off..off + mag_bytes.len()].copy_from_slice(mag_bytes);
        off += mag_bytes.len();
        let crc = crc32(&packet[..off]);
        packet[off..off + CRC_LEN].copy_from_slice(&crc.to_le_bytes());
        off += CRC_LEN;

        if let Err(e) = tx.write(&packet[..off]).await {
            error!("Error writing to uart: {}", e);
        }

        vl53_seq = vl53_seq.wrapping_add(1);
    }
}

#[embassy_executor::task]
async fn led_task(mut led_pwm: SimplePwm<'static, TIM2>) {
    led_pwm.ch1().enable();

    let max = led_pwm.ch1().max_duty_cycle() as f32;
    let mut brightness = 0.0f32;
    let mut step = 0.005f32;

    loop {
        // a sensor fault replaces the breathing with hard blinks: 1 = mag, 2 = imu, 3 = tof
        if let Some(sensor) = fault::current() {
            for _ in 0..sensor.blinks() {
                led_pwm.ch1().set_duty_cycle(max as u32);
                Timer::after_millis(150).await;
                led_pwm.ch1().set_duty_cycle(0);
                Timer::after_millis(250).await;
            }
            Timer::after_millis(1200).await;
            continue;
        }

        brightness += step;
        if brightness >= 1.0 {
            brightness = 1.0;
            step = -step;
        } else if brightness <= 0.0 {
            brightness = 0.0;
            step = -step;
        }

        // `brightness * brightness` gives smooth sine-like breathing
        // and matches human eye perception better than linear fading.
        led_pwm
            .ch1()
            .set_duty_cycle((brightness * brightness * max) as u32);
        Timer::after_millis(4).await;
    }
}


/// f32 LSB to u16, rounded and clamped (u16::MAX is "none" in the header, so stop one short).
fn sat_u16(v: f32) -> u16 {
    libm::roundf(v).clamp(0.0, (u16::MAX - 1) as f32) as u16
}

/// The rest of an 'A' command: an accelerometer calibration from the host, stored if it checks out.
async fn receive_accel_cal(rx: &mut RingBufferedUartRx<'static>) {
    let mut buf = [0u8; accelcal::UPLOAD_LEN];
    let mut got = 0;
    while got < buf.len() {
        match with_timeout(UPLOAD_TIMEOUT, rx.read(&mut buf[got..])).await {
            Ok(Ok(n)) => got += n,
            Ok(Err(e)) => {
                warn!("accel calibration upload: UART error {}, ignored", e);
                return;
            }
            Err(_) => {
                warn!("accel calibration upload: only {} of {} bytes, ignored", got, buf.len());
                return;
            }
        }
    }
    let Some(cal) = accelcal::from_upload(&buf) else {
        warn!("accel calibration upload: bad CRC or values, ignored");
        return;
    };
    match accelcal::save(mpu6050::ACCEL_SETTINGS, &cal).await {
        Ok(()) => info!("accel calibration received and saved to EEPROM: offset {} g", cal.offset),
        Err(e) => error!("accel calibration upload: EEPROM write failed: {}", e),
    }
}

/// Frees an I2C bus a slave holds after the MCU reset mid-transfer: clock SCL until the slave
/// lets go of SDA (at most 9 clocks: the rest of its byte plus the ACK), then send a STOP.
/// If SDA stays low the I2C init after this fails, as loudly as before.
fn i2c_unstick(mut scl: OutputOpenDrain<'_>, mut sda: OutputOpenDrain<'_>) {
    const HALF_PERIOD: Duration = Duration::from_micros(5); // 100 kHz
    block_for(HALF_PERIOD);
    if sda.is_high() && scl.is_high() {
        return;
    }
    let scl_was_high = scl.is_high();
    let mut clocks = 0;
    while sda.is_low() && clocks < 9 {
        scl.set_low();
        block_for(HALF_PERIOD);
        scl.set_high();
        block_for(HALF_PERIOD);
        clocks += 1;
    }
    // STOP: SDA rises while SCL is high
    scl.set_low();
    block_for(HALF_PERIOD);
    sda.set_low();
    block_for(HALF_PERIOD);
    scl.set_high();
    block_for(HALF_PERIOD);
    sda.set_high();
    block_for(HALF_PERIOD);
    // a powered slave stuck mid-byte holds only SDA; both low = it has no power (its pins
    // clamp the lines through their protection diodes) or a line is shorted to GND
    if sda.is_high() && scl.is_high() {
        warn!("I2C3: SDA was held low (reset mid-transfer?), freed after {} clocks", clocks);
    } else {
        error!(
            "I2C3: bus held low: SCL was {}, after {} clocks SCL {} SDA {}. MPU powered? wires?",
            if scl_was_high { "high" } else { "LOW" },
            clocks,
            if scl.is_high() { "high" } else { "LOW" },
            if sda.is_high() { "high" } else { "LOW" },
        );
    }
}
