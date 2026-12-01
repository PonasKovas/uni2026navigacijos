use core::{cell::Cell, mem::MaybeUninit};

use defmt::{info, unwrap, warn};
use embassy_stm32::{
    exti::ExtiInput,
    gpio::Output,
    i2c::{self, I2c, Master},
    interrupt::typelevel::{EXTI4_15, Handler},
    mode, pac,
};
use embassy_sync::blocking_mutex::{Mutex, raw::CriticalSectionRawMutex};
use embassy_time::{Delay, Instant, Timer};
use static_cell::ConstStaticCell;
use vl53l5cx_rs::{PowerMode, Ranging, RangingMode, Resolution, Results, Storage, Uninit};

pub type InitError = vl53l5cx_rs::Error<i2c::Error>;

pub const N_TARGETS: usize = vl53l5cx_rs::TARGETS_PER_ZONE;
/// Distance in mm per zone (8x8, row-major) and target, -1 = no valid target.
pub type Zones = [[i16; N_TARGETS]; 64];

type Bus = I2c<'static, mode::Blocking, Master>;
type Driver<S> = vl53l5cx_rs::Vl53l5cx<'static, Bus, Delay, S>;

// The driver's state (~2.8 KB), here rather than on the stack
static STORAGE: ConstStaticCell<MaybeUninit<Storage<Bus, Delay>>> =
    ConstStaticCell::new(MaybeUninit::uninit());

// Data-ready time, taken in the EXTI interrupt itself. Taking it when the task wakes up made it
// late by however long the executor was busy (a magnetometer bit-banged read ~1 ms, an EEPROM
// save ~50 ms). Must match the INT pin passed to init(): PA6 = EXTI line 6, in EXTI4_15.
const INT_EXTI_LINE: usize = 6;
static INT_TIME: Mutex<CriticalSectionRawMutex, Cell<Option<Instant>>> = Mutex::new(Cell::new(None));

/// Bind before embassy's EXTI handler (which clears the pending bit):
/// `EXTI4_15 => vl53l5cx::IntTimestamp, exti::InterruptHandler<EXTI4_15>`
pub struct IntTimestamp;

impl Handler<EXTI4_15> for IntTimestamp {
    unsafe fn on_interrupt() {
        // the line is unmasked only while next_frame() waits, so an old edge can't land here
        let exti = pac::EXTI;
        if exti.pr(0).read().line(INT_EXTI_LINE) && exti.imr(0).read().line(INT_EXTI_LINE) {
            INT_TIME.lock(|t| t.set(Some(Instant::now())));
        }
    }
}

pub struct Vl53l5cx {
    int: ExtiInput<'static, mode::Async>,
    i2c_rst: Output<'static>,
    lpn: Output<'static>,
    pwr_en: Output<'static>,
    /// None only between a failed re-init and the fault halt that follows it
    uld: Option<Driver<Ranging>>,
}

impl Vl53l5cx {
    pub async fn init(
        int: ExtiInput<'static, mode::Async>,
        i2c_rst: Output<'static>,
        lpn: Output<'static>,
        pwr_en: Output<'static>,
        i2c: Bus,
    ) -> Result<Self, InitError> {
        let mut this = Self {
            int,
            i2c_rst,
            lpn,
            pwr_en,
            uld: None,
        };
        this.bring_up(Driver::new(STORAGE.take(), i2c, Delay)).await?;
        Ok(this)
    }

    /// Start over: power cycle, firmware upload (~3 s, blocks the CPU), configure, range. For a
    /// sensor that stopped answering (seen: NACKs creeping in for minutes, then nothing until a
    /// power cycle).
    pub async fn reinit(&mut self) -> Result<(), InitError> {
        let uld = unwrap!(self.uld.take(), "re-init after a failed one").into_uninit();
        self.bring_up(uld).await
    }

    async fn bring_up(&mut self, uld: Driver<Uninit>) -> Result<(), InitError> {
        // Full power cycle, same order as ST's VL53L5CX_Reset_Sensor. An MCU reset/reflash does
        // not reset the sensor, so it can still be mid-transaction and holding SDA low.
        self.lpn.set_low();
        self.i2c_rst.set_low();
        self.pwr_en.set_low();
        Timer::after_millis(250).await; // rails fully discharged, I2C state gone

        self.pwr_en.set_high();
        Timer::after_millis(20).await;
        self.lpn.set_high();
        Timer::after_millis(100).await; // boot time

        // reset the sensor's I2C interface
        self.i2c_rst.set_high();
        Timer::after_millis(10).await;
        self.i2c_rst.set_low();
        Timer::after_millis(10).await;

        info!("Initializing Vl53l5cx...");

        let mut uld = uld.init().map_err(|(_, e)| e)?;

        uld.set_resolution(Resolution::R8x8)?;
        uld.set_ranging_frequency_hz(15)?;
        uld.set_ranging_mode(RangingMode::Continuous)?;
        uld.set_power_mode(PowerMode::Wakeup)?;

        self.uld = Some(uld.start_ranging().map_err(|e| e.1)?);
        Ok(())
    }
    /// Wait for the next frame and read it into `zones`. Returns its data-ready time.
    pub async fn next_frame(&mut self, zones: &mut Zones) -> Result<Instant, InitError> {
        INT_TIME.lock(|t| t.set(None));
        self.int.wait_for_falling_edge().await;
        let t = INT_TIME.lock(|t| t.take()).unwrap_or_else(|| {
            warn!("VL53L5CX: no data-ready time from the interrupt, using the wake-up time");
            Instant::now()
        });

        let uld = unwrap!(self.uld.as_mut(), "frame after a failed re-init");
        fill_zones(&uld.get_ranging_data()?, zones);
        Ok(t)
    }
}

/// Distance per zone and target in mm, -1 where that target isn't a valid reading.
fn fill_zones(result: &Results<'_>, zones: &mut Zones) {
    for z in 0..64 {
        // Only the first nb_target_detected slots of a zone are from this frame. The rest
        // hold whatever an earlier frame left there, status included.
        let n_targets = unwrap!(result.nb_target_detected(z)) as usize;
        for t in 0..N_TARGETS {
            let val = if t < n_targets && [5, 9].contains(&unwrap!(result.target_status(z, t))) {
                unwrap!(result.distance_mm(z, t))
            } else {
                -1
            };
            zones[z][t] = val;
        }
    }
}
