//! Accelerometer calibration: made on the host (6-position, calibrate_accel.py), uploaded over
//! UART, kept in the EEPROM and sent back in every packet header. The MCU never applies it: the
//! samples stay raw, so recordings carry the calibration they were made with and can be redone.
//!     a = inverse @ (raw - offset),   raw = raw_lsb / accel_lsb_per_g,   all in g

use core::cell::Cell;

use defmt::{info, warn};
use embassy_sync::blocking_mutex::{Mutex, raw::CriticalSectionRawMutex};
use zerocopy::{Immutable, IntoBytes, KnownLayout};

use crate::eeprom;

#[derive(Clone, Copy, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct AccelCal {
    pub offset: [f32; 3],
    /// row-major 3x3
    pub inverse: [f32; 9],
    /// sensor temperature when it was made
    pub temp_c: f32,
}

/// Upload after the command byte: the AccelCal fields as little-endian f32, then their CRC-32.
pub const UPLOAD_LEN: usize = size_of::<AccelCal>() + 4;

const RECORD_MAGIC: [u8; 4] = *b"ACA1";
const RECORD_LEN: usize = 4 + 4 + size_of::<AccelCal>() + 4; // magic, settings, cal, crc
const _: () = assert!(RECORD_LEN == 64);

static CURRENT: Mutex<CriticalSectionRawMutex, Cell<Option<AccelCal>>> = Mutex::new(Cell::new(None));

/// The calibration in use, None if the MCU has none.
pub fn current() -> Option<AccelCal> {
    CURRENT.lock(|c| c.get())
}

fn parse(b: &[u8]) -> AccelCal {
    let f = |i: usize| f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
    AccelCal {
        offset: [f(0), f(1), f(2)],
        inverse: core::array::from_fn(|i| f(3 + i)),
        temp_c: f(12),
    }
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// A received upload, None if its CRC is wrong or a value is not a finite number.
pub fn from_upload(b: &[u8; UPLOAD_LEN]) -> Option<AccelCal> {
    let n = size_of::<AccelCal>();
    if u32_at(b, n) != crate::crc32(&b[..n]) {
        return None;
    }
    let cal = parse(&b[..n]);
    let finite = cal.offset.iter().chain(&cal.inverse).all(|v| v.is_finite()) && cal.temp_c.is_finite();
    finite.then_some(cal)
}

/// At boot: take the stored calibration if it is valid for accelerometer `settings`.
pub async fn load(settings: u32) {
    let mut b = [0u8; RECORD_LEN];
    if let Err(e) = eeprom::read(eeprom::ACCEL_CAL, &mut b).await {
        warn!("accelcal: EEPROM read failed: {}", e);
        return;
    }
    if b[..4] != RECORD_MAGIC {
        info!("accelcal: no calibration in EEPROM");
        return;
    }
    if u32_at(&b, RECORD_LEN - 4) != crate::crc32(&b[..RECORD_LEN - 4]) {
        warn!("accelcal: EEPROM calibration damaged (CRC), ignored");
        return;
    }
    if u32_at(&b, 4) != settings {
        warn!(
            "accelcal: EEPROM calibration made with other sensor settings (0x{:08x}), ignored",
            u32_at(&b, 4)
        );
        return;
    }
    let cal = parse(&b[8..RECORD_LEN - 4]);
    info!(
        "accelcal: loaded from EEPROM: offset {} g, made at {} degC",
        cal.offset, cal.temp_c
    );
    CURRENT.lock(|c| c.set(Some(cal)));
}

/// Store and start using `cal`. Blocks the CPU for ~50 ms (EEPROM writes).
pub async fn save(settings: u32, cal: &AccelCal) -> Result<(), embassy_stm32::flash::Error> {
    let mut b = [0u8; RECORD_LEN];
    b[..4].copy_from_slice(&RECORD_MAGIC);
    b[4..8].copy_from_slice(&settings.to_le_bytes());
    b[8..RECORD_LEN - 4].copy_from_slice(cal.as_bytes());
    let crc = crate::crc32(&b[..RECORD_LEN - 4]);
    b[RECORD_LEN - 4..].copy_from_slice(&crc.to_le_bytes());
    eeprom::write(eeprom::ACCEL_CAL, &b).await?;
    CURRENT.lock(|c| c.set(Some(*cal)));
    Ok(())
}
