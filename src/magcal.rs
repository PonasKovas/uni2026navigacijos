//! Magnetometer hard-iron calibration that runs all the time on the MCU, and its EEPROM copy.
//!
//! With the right center c and radius r every sample sits on a sphere: |m - c| = r, whichever
//! way the board points. Fit as linear least squares, unknowns c and k = r^2 - |c|^2:
//!     2 m.c + k = |m|^2
//! Samples go into ~54 direction bins (latest sample per direction, too old ones dropped), so
//! every direction counts once however long the board was held there. The fit runs once a second.
//! (A^T A)^-1 gives how sure the center is (sigma). Converged = bins on every side of the sphere,
//! small sigma, small residuals.
//!
//! Status: not calibrated -> (fit converges) -> confirmed. With an EEPROM copy it starts as
//! loaded (used right away, not checked yet) and becomes confirmed once samples from enough
//! directions agree with it, or a converged fit from this run replaces it. A confirmed fit
//! keeps following slow changes. Residuals (|m - c| - r) of new samples are checked against the
//! calibration in use: a sample far off is flagged disturbed (and kept out of the bins while
//! confirmed, so passing a steel door doesn't bend the fit).
//! Disturbed samples across many directions for a few seconds = suspect: the calibration in use
//! stays, but the bins start over, and whatever the new fit converges to replaces it.
//! All values in raw LSB of the magnetometer's range.

use crate::eeprom;
use defmt::{error, info, warn};
use zerocopy::{Immutable, IntoBytes, KnownLayout};

// ---------------------------------------------------------------- tuning (first guesses)
const N_BINS: usize = 54; // 6 cube faces x 3 x 3
const MIN_FACE_BINS: usize = 2; // converged needs this many bins on every cube face: a fit from
// one side of the sphere gets pulled off by the model error and its sigma doesn't show it (tested:
// 13 bins with -Y empty landed 3.4 uT from a 27-bin fit while claiming sigma 0.54 uT)
const CONFIRM_BINS: u32 = 8; // a loaded calibration is confirmed by agreeing samples in this many bins
const SIGMA_OK_UT: f32 = 1.0; // center 1-sigma below this = converged
const FIT_RMS_MAX_FRAC: f32 = 0.1; // fit residual RMS below this fraction of r = converged
const BIN_MAX_AGE_S: u16 = 300; // older bins stop counting, so the fit follows slow changes
const REBIN_MAX_SIGMA_FRAC: f32 = 0.25; // regroup bins around a fit's center once sigma < this * r
const DISTURB_MIN_UT: f32 = 3.0; // a sample is disturbed when its residual is over
const DISTURB_FRAC: f32 = 0.15; //   max(DISTURB_MIN_UT, DISTURB_FRAC * r)
const SUSPECT_SECS: usize = 3; // over this many seconds,
const SUSPECT_BAD_FRAC_PCT: u32 = 50; //   more than this % of samples disturbed,
const SUSPECT_MIN_BINS: u32 = 4; //   in at least this many directions = suspect
const SAVE_MOVE_UT: f32 = 1.0; // center or radius moved this much = a different calibration

// ---------------------------------------------------------------- public types
#[derive(Clone, Copy, PartialEq, Eq, defmt::Format)]
#[repr(u8)]
pub enum Status {
    NotCalibrated = 0,
    Loaded = 1, // from EEPROM, not yet checked against this run's data
    Confirmed = 2,
    Suspect = 3, // calibration in use doesn't match the data, a new fit is collecting
}

#[derive(Clone, Copy, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct Cal {
    pub center: [f32; 3],
    pub radius: f32,
    /// center 1-sigma
    pub sigma: f32,
}

/// For logs and (later) the packet.
#[derive(Clone, Copy)]
pub struct Report {
    pub status: Status,
    /// calibration in use
    pub cal: Option<Cal>,
    /// bins in the current fit
    pub bins: u8,
    /// latest fit's center sigma, None if it couldn't fit yet
    pub fit_sigma: Option<f32>,
    /// bit i set when cube face i of directions (+X -X +Y -Y +Z -Z, 9 bins each) has enough
    /// bins for a fit to count (MIN_FACE_BINS)
    pub faces_covered: u8,
    /// residual RMS of recent samples against `cal`
    pub residual_rms: Option<f32>,
    /// the calibration in use differs from the one in EEPROM (or nothing is saved)
    pub unsaved: bool,
}

// ---------------------------------------------------------------- calibration
#[derive(Clone, Copy)]
struct Bin {
    m: [i16; 3],
    t_s: u16, // wraps every 18 h, only differences of minutes matter
    used: bool,
}

const BIN_EMPTY: Bin = Bin {
    m: [0; 3],
    t_s: 0,
    used: false,
};

/// One second of residual checks.
#[derive(Clone, Copy)]
struct Chunk {
    n: u32,
    n_bad: u32,
    sum_e2: f32,
    bad_bins: u64,
}

const CHUNK_EMPTY: Chunk = Chunk {
    n: 0,
    n_bad: 0,
    sum_e2: 0.0,
    bad_bins: 0,
};

struct Fit {
    cal: Cal,
    rms: f32,
    bins: usize,
    /// fewest bins on any cube face
    min_face_bins: usize,
}

pub struct MagCal {
    lsb_per_ut: f32,
    bins: [Bin; N_BINS],
    /// center the bin directions are taken around (best estimate so far)
    bin_center: [f32; 3],
    active: Option<Cal>,
    status: Status,
    saved: Option<Cal>,
    /// the host asked to save the calibration in use
    save_requested: bool,
    chunks: [Chunk; SUSPECT_SECS],
    chunk: usize,
    last_fit: Option<Fit>,
    /// bins where samples agreed with a loaded calibration
    agree_bins: u64,
}

fn sqrtf(x: f32) -> f32 {
    libm::sqrtf(x)
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    sqrtf((0..3).map(|i| (a[i] - b[i]) * (a[i] - b[i])).sum())
}

/// Direction bin of `d`: dominant axis and its sign pick the cube face, the other two
/// components a 3 x 3 cell on it.
fn bin_index(d: [f32; 3]) -> usize {
    let a = [libm::fabsf(d[0]), libm::fabsf(d[1]), libm::fabsf(d[2])];
    let axis = if a[0] >= a[1] && a[0] >= a[2] {
        0
    } else if a[1] >= a[2] {
        1
    } else {
        2
    };
    if a[axis] == 0.0 {
        return 0;
    }
    let face = axis * 2 + (d[axis] < 0.0) as usize;
    let cell = |c: f32| (((c / a[axis] + 1.0) * 1.5) as usize).min(2); // [-1, 1] -> 0..=2
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    face * 9 + cell(d[u]) * 3 + cell(d[v])
}

/// Gauss-Jordan inverse of a 4x4 matrix, None if (nearly) singular.
fn invert4(m: [[f64; 4]; 4]) -> Option<[[f64; 4]; 4]> {
    let mut a = m;
    let mut inv = [[0.0f64; 4]; 4];
    for i in 0..4 {
        inv[i][i] = 1.0;
    }
    for col in 0..4 {
        let pivot = (col..4).max_by(|&x, &y| {
            libm::fabs(a[x][col])
                .partial_cmp(&libm::fabs(a[y][col]))
                .unwrap_or(core::cmp::Ordering::Equal)
        })?;
        if libm::fabs(a[pivot][col]) < 1e-9 {
            return None;
        }
        a.swap(col, pivot);
        inv.swap(col, pivot);
        let p = a[col][col];
        for j in 0..4 {
            a[col][j] /= p;
            inv[col][j] /= p;
        }
        for row in 0..4 {
            if row != col {
                let f = a[row][col];
                for j in 0..4 {
                    a[row][j] -= f * a[col][j];
                    inv[row][j] -= f * inv[col][j];
                }
            }
        }
    }
    Some(inv)
}

impl MagCal {
    pub fn new(lsb_per_gauss: u16, loaded: Option<Cal>) -> Self {
        Self {
            lsb_per_ut: lsb_per_gauss as f32 / 100.0,
            bins: [BIN_EMPTY; N_BINS],
            bin_center: loaded.map_or([0.0; 3], |c| c.center),
            active: loaded,
            status: if loaded.is_some() {
                Status::Loaded
            } else {
                Status::NotCalibrated
            },
            saved: loaded,
            save_requested: false,
            chunks: [CHUNK_EMPTY; SUSPECT_SECS],
            chunk: 0,
            last_fit: None,
            agree_bins: 0,
        }
    }

    /// Center or radius differ by more than SAVE_MOVE_UT.
    fn far(&self, a: &Cal, b: &Cal) -> bool {
        let lim = SAVE_MOVE_UT * self.lsb_per_ut;
        dist(a.center, b.center) > lim || libm::fabsf(a.radius - b.radius) > lim
    }

    fn disturb_limit(&self, cal: &Cal) -> f32 {
        (DISTURB_MIN_UT * self.lsb_per_ut).max(DISTURB_FRAC * cal.radius)
    }

    /// Every sample. Returns true if it's disturbed (far from the calibration in use).
    pub fn update(&mut self, m: [i16; 3], now_s: u32) -> bool {
        let mf = [m[0] as f32, m[1] as f32, m[2] as f32];
        let bin = bin_index([
            mf[0] - self.bin_center[0],
            mf[1] - self.bin_center[1],
            mf[2] - self.bin_center[2],
        ]);

        let mut disturbed = false;
        if let Some(cal) = self.active {
            let e = dist(mf, cal.center) - cal.radius;
            disturbed = libm::fabsf(e) > self.disturb_limit(&cal);
            let c = &mut self.chunks[self.chunk];
            c.n += 1;
            c.sum_e2 += e * e;
            if disturbed {
                c.n_bad += 1;
                c.bad_bins |= 1u64 << bin;
            }
            if !disturbed && self.status == Status::Loaded {
                self.agree_bins |= 1u64 << bin;
            }
        }

        // while confirmed, disturbed samples would only bend a good fit
        if !(disturbed && self.status == Status::Confirmed) {
            self.bins[bin] = Bin {
                m,
                t_s: now_s as u16,
                used: true,
            };
        }
        disturbed
    }

    fn fit(&mut self, now_s: u32) -> Option<Fit> {
        // exact integer sums: |m| <= 32768, so |m|^2 * m * N_BINS fits easily in i64
        let mut ata = [[0i64; 4]; 4];
        let mut atb = [0i64; 4];
        let mut n = 0;
        for b in self.bins.iter_mut() {
            if b.used && (now_s as u16).wrapping_sub(b.t_s) > BIN_MAX_AGE_S {
                b.used = false;
            }
            if !b.used {
                continue;
            }
            n += 1;
            let m = [b.m[0] as i64, b.m[1] as i64, b.m[2] as i64];
            let row = [2 * m[0], 2 * m[1], 2 * m[2], 1];
            let rhs = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
            for i in 0..4 {
                for j in 0..4 {
                    ata[i][j] += row[i] * row[j];
                }
                atb[i] += row[i] * rhs;
            }
        }
        if n < 6 {
            return None;
        }

        let ata_f = ata.map(|r| r.map(|v| v as f64));
        let inv = invert4(ata_f)?;
        let p: [f64; 4] = core::array::from_fn(|i| (0..4).map(|j| inv[i][j] * atb[j] as f64).sum());
        let center = [p[0], p[1], p[2]];
        let r2 = p[3] + center.iter().map(|c| c * c).sum::<f64>();
        if r2 <= 0.0 {
            return None;
        }
        let radius = libm::sqrt(r2);

        // residuals: of the linear equations (for sigma) and geometric (for quality)
        let (mut lin2, mut geo2) = (0.0f64, 0.0f64);
        for b in self.bins.iter().filter(|b| b.used) {
            let m = [b.m[0] as f64, b.m[1] as f64, b.m[2] as f64];
            let lin = 2.0 * (m[0] * p[0] + m[1] * p[1] + m[2] * p[2]) + p[3]
                - (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
            lin2 += lin * lin;
            let d = libm::sqrt(
                (0..3)
                    .map(|i| (m[i] - center[i]) * (m[i] - center[i]))
                    .sum(),
            );
            geo2 += (d - radius) * (d - radius);
        }
        let s2 = lin2 / (n - 4) as f64;
        let var = (0..3).map(|i| inv[i][i]).fold(0.0f64, f64::max) * s2;

        Some(Fit {
            cal: Cal {
                center: center.map(|c| c as f32),
                radius: radius as f32,
                sigma: libm::sqrt(var) as f32,
            },
            rms: libm::sqrt(geo2 / n as f64) as f32,
            bins: n,
            min_face_bins: (0..6)
                .map(|face| {
                    self.bins[face * 9..face * 9 + 9]
                        .iter()
                        .filter(|b| b.used)
                        .count()
                })
                .min()
                .unwrap_or(0),
        })
    }

    fn rebin(&mut self, center: [f32; 3]) {
        self.bin_center = center;
        let old = self.bins;
        self.bins = [BIN_EMPTY; N_BINS];
        for b in old.iter().filter(|b| b.used) {
            let d = [
                b.m[0] as f32 - center[0],
                b.m[1] as f32 - center[1],
                b.m[2] as f32 - center[2],
            ];
            let i = bin_index(d);
            // two old ones in one direction now: keep the newer
            if !self.bins[i].used || (b.t_s.wrapping_sub(self.bins[i].t_s) as i16) > 0 {
                self.bins[i] = *b;
            }
        }
    }

    /// Once a second. Returns a calibration to save to EEPROM now, if any.
    pub fn tick(&mut self, now_s: u32) -> Option<Cal> {
        // suspect: disturbed samples across many directions for SUSPECT_SECS
        if matches!(self.status, Status::Confirmed | Status::Loaded) {
            let (n, bad, dirs) = self.chunks.iter().fold((0, 0, 0u64), |(n, b, d), c| {
                (n + c.n, b + c.n_bad, d | c.bad_bins)
            });
            if n > 0
                && bad * 100 > n * SUSPECT_BAD_FRAC_PCT
                && dirs.count_ones() >= SUSPECT_MIN_BINS
            {
                warn!(
                    "magcal: suspect, {}/{} samples disturbed in {} directions",
                    bad,
                    n,
                    dirs.count_ones()
                );
                if self.status == Status::Confirmed {
                    // the bins hold the old situation; a loaded one's bins are all from this run
                    self.bins = [BIN_EMPTY; N_BINS];
                }
                self.status = Status::Suspect;
            }
        }
        if self.status == Status::Loaded && self.agree_bins.count_ones() >= CONFIRM_BINS {
            info!(
                "magcal: loaded calibration confirmed, samples agree in {} directions",
                self.agree_bins.count_ones()
            );
            self.status = Status::Confirmed;
        }
        self.chunk = (self.chunk + 1) % SUSPECT_SECS;
        self.chunks[self.chunk] = CHUNK_EMPTY;

        let fit = self.fit(now_s);
        let mut save = None;
        if let Some(f) = &fit {
            // group directions around the best center as soon as it is roughly known; with raw
            // directions (around 0) a big offset would squeeze all samples into a few bins
            if f.cal.sigma < REBIN_MAX_SIGMA_FRAC * f.cal.radius {
                self.rebin(f.cal.center);
            }
            let converged = f.min_face_bins >= MIN_FACE_BINS
                && f.cal.sigma < SIGMA_OK_UT * self.lsb_per_ut
                && f.rms < FIT_RMS_MAX_FRAC * f.cal.radius;
            if converged {
                let changed = self.active.is_none_or(|a| self.far(&a, &f.cal));
                if self.status != Status::Confirmed || changed {
                    info!(
                        "magcal: confirmed, center {} LSB, radius {} LSB, sigma {} LSB, {} bins",
                        f.cal.center, f.cal.radius, f.cal.sigma, f.bins
                    );
                }
                if changed {
                    // those residuals were against the calibration being replaced
                    self.chunks = [CHUNK_EMPTY; SUSPECT_SECS];
                }
                self.active = Some(f.cal);
                self.status = Status::Confirmed;

                // Saving blocks everything for ~50 ms (a ToF frame timestamp can come out that late),
                // so it happens on its own only the first time; after that only when asked.
                if self.saved.is_none() {
                    self.saved = Some(f.cal);
                    save = Some(f.cal);
                }
            }
        }
        self.last_fit = fit;

        if core::mem::take(&mut self.save_requested) {
            match (self.status, self.active) {
                (Status::Confirmed, Some(cal)) => {
                    self.saved = Some(cal);
                    save = Some(cal);
                }
                _ => warn!(
                    "magcal: save requested but status is {}, not saved",
                    self.status
                ),
            }
        }
        save
    }

    /// Save the calibration in use at the next tick (only if it is confirmed).
    pub fn request_save(&mut self) {
        self.save_requested = true;
    }

    pub fn report(&self) -> Report {
        let faces: [u8; 6] = core::array::from_fn(|face| {
            self.bins[face * 9..face * 9 + 9]
                .iter()
                .filter(|b| b.used)
                .count() as u8
        });
        let (n, sum_e2) = self
            .chunks
            .iter()
            .fold((0, 0.0), |(n, s), c| (n + c.n, s + c.sum_e2));
        Report {
            status: self.status,
            cal: self.active,
            bins: self.bins.iter().filter(|b| b.used).count() as u8,
            fit_sigma: self.last_fit.as_ref().map(|f| f.cal.sigma),
            faces_covered: (0..6)
                .filter(|&i| faces[i] as usize >= MIN_FACE_BINS)
                .fold(0, |m, i| m | 1 << i),
            residual_rms: (n > 0).then(|| sqrtf(sum_e2 / n as f32)),
            unsaved: self
                .active
                .is_some_and(|a| self.saved.is_none_or(|s| self.far(&s, &a))),
        }
    }
}

// ---------------------------------------------------------------- EEPROM copy
// MCA1 records were made while the range silently stayed at ±30 G: wrong scale, never load them
const RECORD_MAGIC: [u8; 4] = *b"MCA2";

const _: () = assert!(size_of::<Record>() == 32); // load() parses this layout by hand

#[derive(IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
struct Record {
    magic: [u8; 4],
    /// sensor settings the calibration was made with; another value = not valid for us
    settings: u32,
    cal: Cal,
    crc: u32,
}

/// The calibration stored for sensor `settings`; None if nothing valid is stored (never saved,
/// damaged, or made with other settings).
pub async fn load(settings: u32) -> Option<Cal> {
    let mut buf = [0u8; size_of::<Record>()];
    if let Err(e) = eeprom::read(eeprom::MAG_CAL, &mut buf).await {
        error!("magcal: EEPROM read failed: {}", e);
        return None;
    }
    // by hand: a FromBytes derive would do it, but its generated names trip a nightly lint
    let u32_at = |i: usize| u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]);
    let f32_at = |i: usize| f32::from_bits(u32_at(i));
    let r = Record {
        magic: [buf[0], buf[1], buf[2], buf[3]],
        settings: u32_at(4),
        cal: Cal {
            center: [f32_at(8), f32_at(12), f32_at(16)],
            radius: f32_at(20),
            sigma: f32_at(24),
        },
        crc: u32_at(28),
    };
    if r.magic != RECORD_MAGIC {
        info!("magcal: no calibration in EEPROM");
        return None;
    }
    if r.crc != crate::crc32(&buf[..buf.len() - 4]) {
        warn!("magcal: EEPROM calibration damaged (CRC), ignored");
        return None;
    }
    if r.settings != settings {
        warn!(
            "magcal: EEPROM calibration made with other sensor settings (0x{:08x}), ignored",
            r.settings
        );
        return None;
    }
    info!(
        "magcal: loaded from EEPROM: center {} LSB, radius {} LSB, sigma {} LSB",
        r.cal.center, r.cal.radius, r.cal.sigma
    );
    Some(r.cal)
}

/// Blocks the CPU for a few tens of ms (EEPROM writes ~3 ms per word).
pub async fn save(settings: u32, cal: &Cal) -> Result<(), embassy_stm32::flash::Error> {
    let mut r = Record {
        magic: RECORD_MAGIC,
        settings,
        cal: *cal,
        crc: 0,
    };
    let n = size_of::<Record>();
    r.crc = crate::crc32(&r.as_bytes()[..n - 4]);
    eeprom::write(eeprom::MAG_CAL, r.as_bytes()).await
}
