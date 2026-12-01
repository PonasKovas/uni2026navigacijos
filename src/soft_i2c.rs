//! Bit-banged blocking I2C master on any two GPIOs.
//!
//! Only here so the magnetometer module can plug straight into the A0-A4 header, where no
//! hardware I2C pins line up with its pinout. Fine for a few bytes at 50 Hz, nothing more:
//! a 7-byte read keeps the CPU busy for ~1 ms.
//! Relies on the module's own pull-ups (the internal ~40k ones are on too, as a fallback).

use embassy_stm32::gpio::OutputOpenDrain;

// Busy-wait per half clock period. 32 MHz core: 80 cycles = 2.5 µs, so <= 200 kHz
// (asm::delay waits at least this long, on the M0+ about 1.5x longer).
const HALF_PERIOD_CYCLES: u32 = 80;
const STRETCH_MAX_POLLS: u32 = 2000; // ~ a few ms of clock stretching before giving up

#[derive(defmt::Format, Debug, Clone, Copy)]
pub enum Error {
    Nack,
    /// SCL held low by someone else: bus stuck or wiring problem
    SclStuck,
}

pub struct SoftI2c<'d> {
    scl: OutputOpenDrain<'d>,
    sda: OutputOpenDrain<'d>,
}

fn delay() {
    cortex_m::asm::delay(HALF_PERIOD_CYCLES);
}

impl<'d> SoftI2c<'d> {
    /// Both pins must be open-drain outputs, initially released (high).
    pub fn new(scl: OutputOpenDrain<'d>, sda: OutputOpenDrain<'d>) -> Self {
        Self { scl, sda }
    }

    /// Clock out a slave that is stuck mid-byte holding SDA low (e.g. after an MCU reset).
    pub fn recover(&mut self) {
        self.sda.set_high();
        for _ in 0..9 {
            if self.sda.is_high() {
                break;
            }
            self.scl.set_low();
            delay();
            self.scl.set_high();
            delay();
        }
        // a STOP leaves the bus idle
        self.scl.set_low();
        delay();
        self.sda.set_low();
        delay();
        self.scl.set_high();
        delay();
        self.sda.set_high();
        delay();
    }

    fn scl_release(&mut self) -> Result<(), Error> {
        self.scl.set_high();
        let mut polls = 0;
        while self.scl.is_low() {
            polls += 1;
            if polls > STRETCH_MAX_POLLS {
                return Err(Error::SclStuck);
            }
        }
        Ok(())
    }

    fn start(&mut self) -> Result<(), Error> {
        // also works as a repeated start: SCL is low here after a byte
        self.sda.set_high();
        delay();
        self.scl_release()?;
        delay();
        self.sda.set_low();
        delay();
        self.scl.set_low();
        delay();
        Ok(())
    }

    fn stop(&mut self) {
        self.sda.set_low();
        delay();
        let _ = self.scl_release();
        delay();
        self.sda.set_high();
        delay();
    }

    fn write_byte(&mut self, b: u8) -> Result<(), Error> {
        for i in (0..8).rev() {
            if b & (1 << i) != 0 {
                self.sda.set_high();
            } else {
                self.sda.set_low();
            }
            delay();
            self.scl_release()?;
            delay();
            self.scl.set_low();
        }
        // ACK bit
        self.sda.set_high();
        delay();
        self.scl_release()?;
        delay();
        let nack = self.sda.is_high();
        self.scl.set_low();
        delay();
        if nack { Err(Error::Nack) } else { Ok(()) }
    }

    fn read_byte(&mut self, ack: bool) -> Result<u8, Error> {
        let mut b = 0u8;
        self.sda.set_high();
        for _ in 0..8 {
            delay();
            self.scl_release()?;
            delay();
            b = (b << 1) | self.sda.is_high() as u8;
            self.scl.set_low();
        }
        if ack {
            self.sda.set_low();
        }
        delay();
        self.scl_release()?;
        delay();
        self.scl.set_low();
        self.sda.set_high();
        delay();
        Ok(b)
    }

    fn transaction(&mut self, addr: u8, wr: &[u8], rd: &mut [u8]) -> Result<(), Error> {
        if !wr.is_empty() || rd.is_empty() {
            self.start()?;
            self.write_byte(addr << 1)?;
            for &b in wr {
                self.write_byte(b)?;
            }
        }
        if !rd.is_empty() {
            self.start()?;
            self.write_byte((addr << 1) | 1)?;
            let last = rd.len() - 1;
            for (i, b) in rd.iter_mut().enumerate() {
                *b = self.read_byte(i != last)?;
            }
        }
        Ok(())
    }

    /// Write `wr`, then (repeated start) read into `rd`. 7-bit address.
    pub fn write_read(&mut self, addr: u8, wr: &[u8], rd: &mut [u8]) -> Result<(), Error> {
        let res = self.transaction(addr, wr, rd);
        self.stop();
        res
    }

    pub fn write(&mut self, addr: u8, wr: &[u8]) -> Result<(), Error> {
        self.write_read(addr, wr, &mut [])
    }
}
