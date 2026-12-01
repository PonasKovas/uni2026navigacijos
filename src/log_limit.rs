//! At most one log line per second for errors that can repeat at the sample rate (a sensor that
//! breaks while running). The counters in the packet still count every one.

use embassy_time::{Duration, Instant};

const PERIOD: Duration = Duration::from_secs(1);

pub struct LogLimit {
    last: Option<Instant>,
}

impl LogLimit {
    pub const fn new() -> Self {
        Self { last: None }
    }

    /// True if a line may be logged now.
    pub fn ready(&mut self) -> bool {
        let now = Instant::now();
        if self.last.is_some_and(|t| now.saturating_duration_since(t) < PERIOD) {
            return false;
        }
        self.last = Some(now);
        true
    }
}
