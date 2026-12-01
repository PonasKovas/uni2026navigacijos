//! The MCU's data EEPROM, shared by the calibration records. Async lock, so the slow writes
//! (~3 ms per 4 bytes, the CPU stalls meanwhile) never run with interrupts disabled.

use defmt::unwrap;
use embassy_stm32::flash::{Blocking, Error, Flash};
use embassy_sync::{blocking_mutex::raw::CriticalSectionRawMutex, mutex::Mutex};

// layout
pub const MAG_CAL: u32 = 0; // magcal record, 32 B
pub const ACCEL_CAL: u32 = 64; // accelcal record, 64 B

static EEPROM: Mutex<CriticalSectionRawMutex, Option<Flash<'static, Blocking>>> = Mutex::new(None);

pub async fn init(flash: Flash<'static, Blocking>) {
    *EEPROM.lock().await = Some(flash);
}

pub async fn read(offset: u32, buf: &mut [u8]) -> Result<(), Error> {
    unwrap!(EEPROM.lock().await.as_ref()).eeprom_read_slice(offset, buf)
}

pub async fn write(offset: u32, data: &[u8]) -> Result<(), Error> {
    unwrap!(EEPROM.lock().await.as_mut()).eeprom_write_slice(offset, data)
}
