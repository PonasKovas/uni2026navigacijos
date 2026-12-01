//! Sensor init failure: stop, and make it impossible to miss.
//!
//! No panic/reboot loop. The LED blinks the sensor's code (N short blinks, pause), defmt repeats
//! the error, and every UART request gets an ASCII line "ERR <sensor>: <details>\n" instead of a
//! packet (host/lib/navlink.py raises on it).

use core::{cell::Cell, fmt};

use defmt::{error, warn};
use embassy_futures::select::{Either, select};
use embassy_stm32::{
    mode::Async,
    usart::{RingBufferedUartRx, UartTx},
};
use embassy_sync::blocking_mutex::{Mutex, raw::CriticalSectionRawMutex};
use embassy_time::{Duration, Timer};

use crate::REQ_BYTE;

const REPEAT_LOG: Duration = Duration::from_secs(2);

#[derive(Clone, Copy)]
pub enum Sensor {
    Mag,
    Imu,
    Tof,
}

impl Sensor {
    /// LED blinks per cycle
    pub fn blinks(self) -> u8 {
        match self {
            Sensor::Mag => 1,
            Sensor::Imu => 2,
            Sensor::Tof => 3,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Sensor::Mag => "mag",
            Sensor::Imu => "imu",
            Sensor::Tof => "tof",
        }
    }
}

static FAULT: Mutex<CriticalSectionRawMutex, Cell<Option<Sensor>>> = Mutex::new(Cell::new(None));

/// Which sensor failed, if any. The LED task polls this.
pub fn current() -> Option<Sensor> {
    FAULT.lock(|f| f.get())
}

/// Fixed-size text buffer, so `{:?}` of an error can go out over UART. Cuts off when full.
struct Line {
    buf: [u8; 160],
    len: usize,
}

impl fmt::Write for Line {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let n = s.len().min(self.buf.len() - 1 - self.len); // keep room for '\n'
        self.buf[self.len..self.len + n].copy_from_slice(&s.as_bytes()[..n]);
        self.len += n;
        Ok(())
    }
}

pub async fn halt(
    sensor: Sensor,
    tx: &mut UartTx<'static, Async>,
    rx: &mut RingBufferedUartRx<'static>,
    details: fmt::Arguments<'_>,
) -> ! {
    FAULT.lock(|f| f.set(Some(sensor)));

    let mut line = Line {
        buf: [0; 160],
        len: 0,
    };
    let _ = fmt::write(&mut line, format_args!("ERR {}: {}", sensor.name(), details));
    line.buf[line.len] = b'\n';
    let wire = &line.buf[..line.len + 1];
    // a cut-off can split a multi-byte char; Debug output of our error types is ASCII anyway
    let text = core::str::from_utf8(&wire[..line.len]).unwrap_or("ERR (non-UTF-8 details)");

    error!("SENSOR FAULT, halted: {=str}", text);
    loop {
        let mut b = [0u8; 16];
        match select(rx.read(&mut b), Timer::after(REPEAT_LOG)).await {
            Either::First(Ok(n)) if b[..n].contains(&REQ_BYTE) => {
                if let Err(e) = tx.write(wire).await {
                    warn!("UART write error: {}", e);
                }
            }
            Either::First(Ok(_)) => {}
            Either::First(Err(e)) => warn!("UART rx error: {}", e),
            Either::Second(()) => error!("SENSOR FAULT, halted: {=str}", text),
        }
    }
}
