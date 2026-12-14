//! Host hardware vitals read from /proc and /sys — the Task-Manager side
//! of SysKamling. A Sampler carries the previous counter snapshot so each
//! scan returns usage *rates* (CPU %, bytes/s) instead of raw totals.

use std::fs;
use std::time::Instant;

/// One snapshot of host vitals, all rates computed against the prior scan.
#[derive(Clone, Debug, Default)]
pub struct HwSample {
    /// Aggregate CPU busy percent across all cores (0..=100*ncpu scaled to 0..100).
    pub cpu_pct: f64,
    /// Per-core busy percent.
    pub per_core: Vec<f64>,
    pub load1: f64,
    pub load5: f64,
    pub load15: f64,
    pub ncpu: usize,
    // memory, bytes
    pub mem_total: u64,
    pub mem_avail: u64,
    pub swap_total: u64,
    pub swap_free: u64,
    // disk I/O since last scan, bytes/s (summed over physical devices)
    pub disk_read_bps: f64,
    pub disk_write_bps: f64,
    // network since last scan, bytes/s (summed over non-loop interfaces)
    pub net_rx_bps: f64,
    pub net_tx_bps: f64,
    /// Hottest coretemp/mtemp sensor reading, Celsius, if any. Kept for
    /// summary strips that just want "the hottest thing on the box".
    pub temp_c: Option<f64>,
    /// Uptime seconds.
    pub uptime: f64,
    /// Named temperature sensors worth showing (CPU package, GPU edge,
    /// NVMe composite, …) — hottest per device group first.
    pub sensors: Vec<TempSensor>,
    /// CPU package temperature (k10temp Tctl / coretemp Package), if known.
    pub cpu_temp_c: Option<f64>,
    /// Hottest GPU sensor, if any.
    pub gpu_temp_c: Option<f64>,
    /// Per physical disk: live rates plus lifetime counters.
    pub disks: Vec<DiskStat>,
    /// PSU telemetry, when a monitorable power supply is attached (the MSI
    /// PSU's USB link binds the `msipsu` hwmon driver). The total is the
    /// output side: everything the system draws, minus PSU conversion loss.
    pub psu: Option<PsuStat>,
    /// RAPL (powercap) domains with live watts. Empty when powercap is
    /// absent or its energy counters are not readable — `energy_uj` is
    /// root-only (0400) on most installs, so this is often empty.
    pub rapl: Vec<RaplDomain>,
}

/// One PSU output rail, e.g. +12 V: 11.75 V · 44.3 A · 520 W.
#[derive(Clone, Debug)]
pub struct PsuRail {
    /// Rail name from the sysfs label, e.g. "+12v".
    pub label: String,
    /// Output voltage in volts.
    pub volts: Option<f64>,
    /// Output current in amps.
    pub amps: Option<f64>,
    /// volts × amps, when both are known.
    pub watts: Option<f64>,
}

/// Live stats for a PSU that exposes itself through hwmon.
#[derive(Clone, Debug)]
pub struct PsuStat {
    /// hwmon driver name ("msipsu").
    pub driver: String,
    /// Total output power in watts (power1_input is in microwatts).
    pub power_w: f64,
    /// AC input voltage in volts, when exposed (in0).
    pub input_v: Option<f64>,
    /// Output rails with voltage, current and derived wattage.
    pub rails: Vec<PsuRail>,
    /// PSU fan speed in RPM.
    pub fan_rpm: Option<u32>,
    /// PSU internal temperature in Celsius.
    pub temp_c: Option<f64>,
}

/// One powercap (RAPL) domain: a CPU package, core group, uncore or DRAM
/// energy counter turned into average watts between two samples.
#[derive(Clone, Debug)]
pub struct RaplDomain {
    /// Domain name from sysfs, e.g. "package-0", "core", "dram".
    pub name: String,
    /// True for package-level domains — one per physical CPU.
    pub is_package: bool,
    /// Average watts since the previous sample. None on the first sample
    /// (no delta yet) or when the counter jumped reset.
    pub watts: Option<f64>,
}

/// One named temperature sensor, e.g. ("CPU", "Tctl", 72.4).
#[derive(Clone, Debug)]
pub struct TempSensor {
    pub group: &'static str, // "cpu" | "gpu" | "nvme" | "other"
    pub label: String,
    pub c: f64,
}

/// Live + lifetime stats for one whole physical disk.
#[derive(Clone, Debug, Default)]
pub struct DiskStat {
    pub name: String,
    pub read_bps: f64,
    pub write_bps: f64,
    /// Lifetime bytes read/written (sectors × 512).
    pub total_read: u64,
    pub total_write: u64,
    /// Lifetime completed IOs.
    pub reads: u64,
    pub writes: u64,
    /// Weighted-busy milliseconds since boot (for the avg-queue figure).
    pub ms_weighted: u64,
    /// NVMe drive temperature, Celsius, when exposed via hwmon.
    pub temp_c: Option<f64>,
    /// Seconds of uptime at sample time, used for lifetime averages.
    pub uptime: f64,
}

/// Full /proc/diskstats row for one whole physical device.
pub struct DiskRow {
    pub name: String,
    pub reads: u64,         // completed read IOs
    pub reads_sectors: u64, // 512 B sectors
    pub writes: u64,
    pub writes_sectors: u64,
    pub ms_weighted: u64,
}

/// Per-device counters kept between scans for rate computation.
struct Counters {
    at: Instant,
    /// aggregate: [user, nice, system, idle, iowait, irq, softirq, steal]
    cpu_all: [u64; 8],
    cpu_cores: Vec<[u64; 8]>,
    disk: Vec<(String, u64, u64)>, // name, sectors read, sectors written
    net: Vec<(String, u64, u64)>,  // iface, rx bytes, tx bytes
    /// powercap domains: dir, energy counter, counter range (µJ)
    rapl: Vec<(String, u64, u64)>,
}

#[derive(Default)]
pub struct Sampler {
    prev: Option<Counters>,
}

impl Sampler {
    /// Read /proc & /sys once; rates come from the delta vs the previous call.
    pub fn sample(&mut self) -> HwSample {
        let mut s = HwSample::default();
        s.uptime = read_f64("/proc/uptime", 0);

        // ---- CPU ----------------------------------------------------------
        let (all, cores) = read_cpu_times();
        s.ncpu = cores.len().max(1);
        let now = Instant::now();
        let rapl_now = rapl_domains();
        if let Some(p) = &self.prev {
            let dt = now.duration_since(p.at).as_secs_f64().max(1e-3);
            s.cpu_pct = busy_pct(&p.cpu_all, &all);
            s.per_core = p
                .cpu_cores
                .iter()
                .zip(&cores)
                .map(|(a, b)| busy_pct(a, b))
                .collect();
            // disk: full stats rows (sectors in 512 B units) -> per-disk
            // live rates plus lifetime counters, and the summed totals.
            let cur_disks = diskstats_full();
            let mut dr = 0u64;
            let mut dw = 0u64;
            for d in &cur_disks {
                let Some(prev) = p.disk.iter().find(|(n, _, _)| *n == d.name) else {
                    continue;
                };
                let rd = d.reads_sectors.saturating_sub(prev.1);
                let wr = d.writes_sectors.saturating_sub(prev.2);
                dr += rd;
                dw += wr;
                s.disks.push(DiskStat {
                    name: d.name.clone(),
                    read_bps: rd as f64 * 512.0 / dt,
                    write_bps: wr as f64 * 512.0 / dt,
                    total_read: d.reads_sectors * 512,
                    total_write: d.writes_sectors * 512,
                    reads: d.reads,
                    writes: d.writes,
                    ms_weighted: d.ms_weighted,
                    temp_c: None,
                    uptime: s.uptime,
                });
            }
            s.disk_read_bps = dr as f64 * 512.0 / dt;
            s.disk_write_bps = dw as f64 * 512.0 / dt;
            let mut rx = 0u64;
            let mut tx = 0u64;
            for (name, r, t) in &s_netdev() {
                if let Some((_, pr, pt)) = p.net.iter().find(|(n, _, _)| n == name) {
                    rx += r.saturating_sub(*pr);
                    tx += t.saturating_sub(*pt);
                }
            }
            s.net_rx_bps = rx as f64 / dt;
            s.net_tx_bps = tx as f64 / dt;
            // RAPL: average watts per domain from the energy-counter delta,
            // wrapping at max_energy_range_uj when the counter rolls over.
            for (dir, name, is_pkg, cur) in &rapl_now {
                let Some((c_energy, c_max)) = *cur else {
                    continue;
                };
                let Some((_, p_energy, p_max)) = p.rapl.iter().find(|(d, _, _)| d == dir) else {
                    continue;
                };
                let max = c_max.max(*p_max).max(1);
                s.rapl.push(RaplDomain {
                    name: name.clone(),
                    is_package: *is_pkg,
                    watts: rapl_watts(*p_energy, c_energy, max, dt),
                });
            }
        }
        // ---- power supply: total draw + rails from the msipsu hwmon ----
        s.psu = scan_psu("/sys/class/hwmon");
        self.prev = Some(Counters {
            at: now,
            cpu_all: all,
            cpu_cores: cores.clone(),
            disk: cur_disk_keys(),
            net: s_netdev(),
            rapl: rapl_now
                .iter()
                .filter_map(|(d, _, _, e)| e.map(|(en, max)| (d.clone(), en, max)))
                .collect(),
        });

        // ---- load average --------------------------------------------------
        if let Ok(u) = fs::read_to_string("/proc/loadavg") {
            let mut it = u.split_whitespace();
            s.load1 = it.next().and_then(|w| w.parse().ok()).unwrap_or(0.0);
            s.load5 = it.next().and_then(|w| w.parse().ok()).unwrap_or(0.0);
            s.load15 = it.next().and_then(|w| w.parse().ok()).unwrap_or(0.0);
        }

        // ---- memory --------------------------------------------------------
        let mi = fs::read_to_string("/proc/meminfo").unwrap_or_default();
        for line in mi.lines() {
            let mut it = line.split_whitespace();
            let (Some(key), Some(val)) = (it.next(), it.next()) else {
                continue;
            };
            let kb: u64 = val.parse().unwrap_or(0);
            match key {
                "MemTotal:" => s.mem_total = kb * 1024,
                "MemAvailable:" => s.mem_avail = kb * 1024,
                "SwapTotal:" => s.swap_total = kb * 1024,
                "SwapFree:" => s.swap_free = kb * 1024,
                _ => {}
            }
        }

        // ---- temperatures (millidegrees from hwmon, named per device) ----
        let sensors = hwmon_sensors();
        s.temp_c = sensors
            .iter()
            .map(|x| x.c)
            .fold(None::<f64>, |a, b| Some(a.map_or(b, |a| a.max(b))));
        s.cpu_temp_c = sensors
            .iter()
            .filter(|x| x.group == "cpu")
            .map(|x| x.c)
            .fold(None::<f64>, |a, b| Some(a.map_or(b, |a| a.max(b))));
        s.gpu_temp_c = sensors
            .iter()
            .filter(|x| x.group == "gpu")
            .map(|x| x.c)
            .fold(None::<f64>, |a, b| Some(a.map_or(b, |a| a.max(b))));
        for d in &mut s.disks {
            // NVMe hwmon dirs live under the controller, e.g. /sys/class/nvme/nvme0/hwmon1
            if let Some(n) = d.name.strip_prefix("nvme") {
                let idx: usize = n
                    .chars()
                    .take_while(|c| c.is_ascii_digit())
                    .collect::<String>()
                    .parse()
                    .unwrap_or(0);
                let ctrl = format!("/sys/class/nvme/nvme{idx}");
                if let Ok(entries) = fs::read_dir(&ctrl) {
                    for e in entries.flatten() {
                        let p = e.path();
                        if p.file_name()
                            .is_some_and(|f| f.to_string_lossy().starts_with("hwmon"))
                        {
                            if let Ok(v) = fs::read_to_string(p.join("temp1_input")) {
                                if let Ok(m) = v.trim().parse::<f64>() {
                                    // virtual/VM controllers report junk here:
                                    // -273150 m°C (absolute-zero "unavailable"
                                    // sentinel) or small negatives. Same window
                                    // hwmon_sensors() uses for real readings.
                                    let c = m / 1000.0;
                                    if c > 0.0 && c < 150.0 {
                                        d.temp_c = Some(c);
                                    }
                                }
                            }
                            break;
                        }
                    }
                }
            }
        }
        s.sensors = sensors;
        // fallback for any NVMe disk whose controller dir exposed no hwmon:
        // the generic scan above already saw the drive's composite sensor
        if s.sensors.iter().any(|x| x.group == "nvme") {
            let nvme_temp = s
                .sensors
                .iter()
                .filter(|x| x.group == "nvme")
                .map(|x| x.c)
                .fold(None::<f64>, |a, b| Some(a.map_or(b, |a| a.max(b))));
            for d in &mut s.disks {
                if d.temp_c.is_none() && d.name.starts_with("nvme") {
                    d.temp_c = nvme_temp;
                }
            }
        }
        s
    }
}

fn read_f64(path: &str, field: usize) -> f64 {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| s.split_whitespace().nth(field).and_then(|w| w.parse().ok()))
        .unwrap_or(0.0)
}

/// Parse /proc/stat: aggregate "cpu " line and every "cpuN" line into
/// busy-component tuples.
fn read_cpu_times() -> ([u64; 8], Vec<[u64; 8]>) {
    let txt = fs::read_to_string("/proc/stat").unwrap_or_default();
    let mut all = [0u64; 8];
    let mut cores = Vec::new();
    for line in txt.lines() {
        let mut it = line.split_whitespace();
        let Some(name) = it.next() else { continue };
        let vals: [u64; 8] =
            std::array::from_fn(|_i| it.next().and_then(|w| w.parse().ok()).unwrap_or(0));
        if name == "cpu" {
            all = vals;
        } else if name.starts_with("cpu") {
            cores.push(vals);
        }
    }
    (all, cores)
}

/// Busy percent between two 8-field /proc/stat tuples.
/// Fields: user nice system idle iowait irq softirq steal.
fn busy_pct(prev: &[u64; 8], cur: &[u64; 8]) -> f64 {
    let d: Vec<u64> = (0..8).map(|i| cur[i].saturating_sub(prev[i])).collect();
    let total: u64 = d.iter().sum();
    if total == 0 {
        return 0.0;
    }
    // idle = idle + iowait
    let idle = d[3] + d[4];
    (total - idle) as f64 / total as f64 * 100.0
}

/// Keys-only snapshot for the previous-scan slot.
fn cur_disk_keys() -> Vec<(String, u64, u64)> {
    diskstats_full()
        .into_iter()
        .map(|d| (d.name, d.reads_sectors, d.writes_sectors))
        .collect()
}

/// Full physical-device rows: name plus the counter fields we need.
/// Field layout (0-based after name): 3=reads, 5=reads_sectors, 7=writes,
/// 9=writes_sectors, 12=ms_busy, 15=ms_weighted (per kernel Documentation).
fn diskstats_full() -> Vec<DiskRow> {
    let txt = fs::read_to_string("/proc/diskstats").unwrap_or_default();
    let mut out = Vec::new();
    for line in txt.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 14 {
            continue;
        }
        let name = f[2];
        if name.starts_with("loop")
            || name.starts_with("ram")
            || name.starts_with("zram")
            || name.starts_with("dm-")
        {
            continue;
        }
        if is_partition(name) {
            continue;
        }
        let g = |i: usize| f.get(i).and_then(|v| v.parse().ok()).unwrap_or(0);
        out.push(DiskRow {
            name: name.to_string(),
            reads: g(3),
            reads_sectors: g(5),
            writes: g(7),
            writes_sectors: g(9),
            ms_weighted: g(13),
        });
    }
    out
}

fn is_partition(name: &str) -> bool {
    // nvme0n1p2, mmcblk0p1: 'p<digits>' suffix where the base names a disk
    if let Some(i) = name.rfind('p') {
        let (base, tail) = (&name[..i], &name[i + 1..]);
        if !tail.is_empty()
            && tail.chars().all(|c| c.is_ascii_digit())
            && base
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric())
            && (base.contains('n') || base.contains("blk"))
        {
            return true;
        }
    }
    // sdX1 style: trailing digits after a short all-letter prefix
    let trimmed = name.trim_end_matches(|c: char| c.is_ascii_digit());
    trimmed != name && trimmed.len() <= 4 && trimmed.chars().all(|c| c.is_ascii_alphabetic())
}

/// /proc/net/dev -> (iface, rx_bytes, tx_bytes), skipping loopback.
fn s_netdev() -> Vec<(String, u64, u64)> {
    let txt = fs::read_to_string("/proc/net/dev").unwrap_or_default();
    let mut out = Vec::new();
    for line in txt.lines().skip(2) {
        let Some((name, rest)) = line.split_once(':') else {
            continue;
        };
        let f: Vec<&str> = rest.split_whitespace().collect();
        if f.len() < 9 {
            continue;
        }
        let name = name.trim();
        if name == "lo" {
            continue;
        }
        let rx = f[0].parse().unwrap_or(0);
        let tx = f[8].parse().unwrap_or(0);
        out.push((name.to_string(), rx, tx));
    }
    out
}

/// Average watts from a powercap energy counter (µJ) over `dt` seconds.
/// The counter wraps at `max`; a wrap is handled by adding the remainder.
fn rapl_watts(prev: u64, cur: u64, max: u64, dt: f64) -> Option<f64> {
    let dt = dt.max(1e-3);
    let delta = if cur >= prev {
        cur - prev
    } else {
        // wrapped: remainder of the old range plus the new value
        max.saturating_sub(prev).saturating_add(cur)
    };
    Some(delta as f64 * 1e-6 / dt) // µJ -> J -> W
}

/// One powercap domain scan row: dir name, domain name, is_package,
/// Option<(energy_uj, max_energy_range_uj)>.
type RaplEntry = (String, String, bool, Option<(u64, u64)>);

/// All powercap domains under /sys/class/powercap, sorted by dir name.
/// energy_uj is 0400 root on most installs — unreadable domains carry
/// None and simply drop out. The bare "intel-rapl"/"amd-rapl" symlink
/// (no ':') is skipped.
fn rapl_domains() -> Vec<RaplEntry> {
    let Ok(entries) = fs::read_dir("/sys/class/powercap") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for e in entries.flatten() {
        let dir_name = e.file_name().to_string_lossy().into_owned();
        if !dir_name.contains(':') {
            continue;
        }
        let dir = e.path();
        let name = fs::read_to_string(dir.join("name"))
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        let energy = fs::read_to_string(dir.join("energy_uj"))
            .ok()
            .and_then(|s| s.trim().parse().ok());
        let max = fs::read_to_string(dir.join("max_energy_range_uj"))
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0);
        let is_package = name.starts_with("package");
        out.push((dir_name, name, is_package, energy.map(|en| (en, max))));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// energy_uj counter files under the powercap tree, one per `name:name`
/// domain dir (the bare "intel-rapl" symlink carries none). Backs the
/// grant / needs-grant checks below.
fn rapl_energy_files(base: &std::path::Path) -> Vec<std::path::PathBuf> {
    let Ok(entries) = fs::read_dir(base) else {
        return Vec::new();
    };
    let mut out: Vec<_> = entries
        .flatten()
        .map(|e| e.path().join("energy_uj"))
        .filter(|p| {
            p.parent()
                .and_then(|d| d.file_name())
                .map(|n| n.to_string_lossy().contains(':'))
                .unwrap_or(false)
                && p.exists()
        })
        .collect();
    out.sort();
    out
}

/// True when the kernel exposes RAPL counters but the current user cannot
/// read them (0400 root on most installs) — the state the GUI's
/// "Enable CPU power" button exists for. False when powercap is absent or
/// every counter is already readable.
pub fn rapl_grant_needed() -> bool {
    let files = rapl_energy_files(std::path::Path::new("/sys/class/powercap"));
    !files.is_empty()
        && files
            .iter()
            .any(|f| fs::OpenOptions::new().read(true).open(f).is_err())
}

/// Flip every RAPL energy counter to 0444 so unprivileged users can read
/// them — the same tradeoff a udev rule makes, resets at reboot. The GUI
/// runs this as root through pkexec; manually it is `sudo syskamling
/// rapl-grant`.
pub fn grant_rapl() -> std::io::Result<Vec<std::path::PathBuf>> {
    grant_rapl_in(std::path::Path::new("/sys/class/powercap"))
}

/// Testable core of [`grant_rapl`]: chmod every energy_uj under `base` to
/// 0444. Errors when no powercap domain exists at all.
fn grant_rapl_in(base: &std::path::Path) -> std::io::Result<Vec<std::path::PathBuf>> {
    use std::os::unix::fs::PermissionsExt;
    let files = rapl_energy_files(base);
    if files.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "no powercap energy counters found (kernel without RAPL?)",
        ));
    }
    for f in &files {
        fs::set_permissions(f, fs::Permissions::from_mode(0o444))?;
    }
    Ok(files)
}

/// Find the PSU's hwmon dir (driver `msipsu`) and parse total power,
/// per-rail voltage/current, fan RPM and temperature. `root` is a parameter
/// so tests can point it at a fake sysfs tree.
fn scan_psu(root: &str) -> Option<PsuStat> {
    let entries = fs::read_dir(root).ok()?;
    for e in entries.flatten() {
        let dir = e.path();
        let driver = fs::read_to_string(dir.join("name"))
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        if driver != "msipsu" {
            continue;
        }
        let num = |f: &str| {
            fs::read_to_string(dir.join(f))
                .ok()
                .and_then(|s| s.trim().parse::<f64>().ok())
        };
        // total output power: the first power{N}_input, in microwatts
        let power_w = (0..8)
            .filter_map(|i| num(&format!("power{i}_input")))
            .next()?
            / 1e6;
        let input_v = (0..8)
            .filter_map(|i| num(&format!("in{i}_input")))
            .next()
            .map(|mv| mv / 1000.0);
        // rails: curr{i} pairs with in{i} (in0 is the AC input, skipped);
        // currents are milliamps, voltages millivolts
        let mut rails = Vec::new();
        for i in 1..=8 {
            let Some(ma) = num(&format!("curr{i}_input")) else {
                continue;
            };
            let label = fs::read_to_string(dir.join(format!("curr{i}_label")))
                .ok()
                .map(|s| s.trim().trim_start_matches("curr ").trim().to_string())
                .unwrap_or_else(|| format!("rail {i}"));
            let volts = num(&format!("in{i}_input")).map(|mv| mv / 1000.0);
            let amps = Some(ma / 1000.0);
            rails.push(PsuRail {
                label,
                watts: volts.zip(amps).map(|(v, a)| v * a),
                volts,
                amps,
            });
        }
        let fan_rpm = num("fan1_input").map(|v| v as u32);
        let temp_c = num("temp1_input").map(|v| v / 1000.0);
        return Some(PsuStat {
            driver,
            power_w,
            input_v,
            rails,
            fan_rpm,
            temp_c,
        });
    }
    None
}

/// hwmon driver names grouped by what they measure.
fn sensor_group(driver: &str) -> &'static str {
    if driver.starts_with("k10temp")
        || driver.starts_with("k8temp")
        || driver.starts_with("coretemp")
        || driver.starts_with("zenpower")
        || driver.contains("thermal")
    {
        "cpu"
    } else if driver.starts_with("amdgpu")
        || driver.starts_with("nvidia")
        || driver.starts_with("nouveau")
        || driver.starts_with("i915")
        || driver.starts_with("radeon")
    {
        "gpu"
    } else if driver.starts_with("nvme") {
        "nvme"
    } else {
        "other"
    }
}

/// Scan every hwmon directory and return the named temperature inputs that
/// are worth showing: package/edge/composite sensors first, one hottest per
/// device. Sensors without labels are included only for "other" devices.
fn hwmon_sensors() -> Vec<TempSensor> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/class/hwmon") else {
        return out;
    };
    for e in entries.flatten() {
        let dir = e.path();
        let driver = fs::read_to_string(dir.join("name"))
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        let group = sensor_group(&driver);
        let Ok(files) = fs::read_dir(&dir) else {
            continue;
        };
        let mut named: Vec<(String, f64)> = Vec::new();
        let mut unnamed: Vec<f64> = Vec::new();
        for l in files.flatten() {
            let fname = l.file_name().to_string_lossy().into_owned();
            let Some(rest) = fname.strip_prefix("temp") else {
                continue;
            };
            let numeric = rest.chars().next().is_some_and(|c| c.is_ascii_digit());
            if !numeric || &rest[1..] != "input" {
                continue;
            }
            let idx = &rest[..rest.len() - "input".len()];
            let Ok(v) = fs::read_to_string(l.path()) else {
                continue;
            };
            let Ok(milli) = v.trim().parse::<f64>() else {
                continue;
            };
            let c = milli / 1000.0;
            if c <= 0.0 || c > 150.0 {
                continue;
            }
            let label = fs::read_to_string(dir.join(format!("temp{idx}_label")))
                .map(|s| s.trim().to_string())
                .unwrap_or_default();
            if !label.is_empty() {
                named.push((label, c));
            } else {
                unnamed.push(c);
            }
        }
        // Skip devices nobody cares about (battery gauges, WiFi PHYs, NIC
        // PHYs) unless they carry a labelled sensor of a known group.
        if group == "other" && named.is_empty() {
            continue;
        }
        if named.is_empty() {
            if let Some(c) = unnamed
                .into_iter()
                .fold(None::<f64>, |a, b| Some(a.map_or(b, |a| a.max(b))))
            {
                out.push(TempSensor {
                    group,
                    label: driver,
                    c,
                });
            }
            continue;
        }
        // keep the meaningful labels: Tctl, edge, Composite; drop per-core
        // duplicates (Tccd*) and secondary NVMe sensors ("Sensor 1/2")
        named.retain(|(l, _)| {
            !(l.starts_with("Tccd") || l.starts_with("Sensor") || l.starts_with("aux"))
        });
        for (label, c) in named {
            out.push(TempSensor { group, label, c });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn busy_pct_computes_delta_usage() {
        let prev = [100, 0, 100, 700, 100, 0, 0, 0]; // 1000 total, 800 idle
        let cur = [200, 0, 200, 1500, 100, 0, 0, 0]; // delta: 100+0+100+800+0 = 1000, idle 800
        assert!((busy_pct(&prev, &cur) - 20.0).abs() < 0.01);
    }

    #[test]
    fn busy_pct_zero_total_is_zero() {
        let a = [1, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(busy_pct(&a, &a), 0.0);
    }

    #[test]
    fn diskstats_skips_partitions_and_virtual() {
        let rows = diskstats_full();
        for d in &rows {
            assert!(
                !d.name.starts_with("loop"),
                "loop device leaked in: {}",
                d.name
            );
            assert!(!is_partition(&d.name), "partition leaked in: {}", d.name);
        }
    }

    #[test]
    fn is_partition_classifies_common_names() {
        assert!(is_partition("sda2"));
        assert!(is_partition("nvme0n1p1"));
        assert!(is_partition("mmcblk0p3"));
        assert!(!is_partition("sda"));
        assert!(!is_partition("nvme0n1"));
        assert!(!is_partition("vda"));
    }

    #[test]
    fn netdev_has_real_interfaces_not_loopback() {
        let rows = s_netdev();
        assert!(!rows.iter().any(|(n, _, _)| n == "lo"));
    }

    #[test]
    fn live_sample_reports_plausible_vitals() {
        let mut s = Sampler::default();
        let a = s.sample();
        std::thread::sleep(Duration::from_millis(120));
        let b = s.sample();
        assert!(b.mem_total > 0, "mem_total must be read");
        assert!(b.ncpu >= 1);
        assert!(b.uptime > 0.0);
        assert!(
            b.cpu_pct >= 0.0 && b.cpu_pct <= 100.0,
            "cpu_pct out of range: {}",
            b.cpu_pct
        );
        assert_eq!(b.per_core.len(), b.ncpu);
        // second sample has a real interval: rates are finite and non-negative
        assert!(b.disk_read_bps >= 0.0 && b.net_rx_bps >= 0.0);
        assert!(a.cpu_pct == 0.0, "first sample has no rate yet");
    }

    #[test]
    fn live_sample_reports_named_sensors() {
        let mut s = Sampler::default();
        s.sample();
        std::thread::sleep(Duration::from_millis(120));
        let b = s.sample();
        // on any Linux box with hwmon sensors there is at least one CPU temp;
        // on a bare VM there may be none, but groups must be consistent.
        for x in &b.sensors {
            assert!(
                x.c > 0.0 && x.c < 150.0,
                "implausible sensor {}={}",
                x.label,
                x.c
            );
            assert!(matches!(x.group, "cpu" | "gpu" | "nvme" | "other"));
            assert!(!x.label.is_empty());
        }
        // derived aggregates must agree with the sensor list
        if let Some(t) = b.cpu_temp_c {
            assert!(b
                .sensors
                .iter()
                .any(|x| x.group == "cpu" && (x.c - t).abs() < 0.01));
        }
        if let Some(t) = b.temp_c {
            assert!(b.sensors.iter().any(|x| (x.c - t).abs() < 0.01));
        }
    }

    #[test]
    fn per_disk_stats_have_lifetime_counters_and_rates() {
        let mut s = Sampler::default();
        s.sample();
        std::thread::sleep(Duration::from_millis(120));
        let b = s.sample();
        assert!(!b.disks.is_empty(), "expected at least one physical disk");
        for d in &b.disks {
            assert!(d.read_bps >= 0.0 && d.write_bps >= 0.0);
            assert!(d.uptime > 0.0);
            if let Some(t) = d.temp_c {
                assert!(t > 0.0 && t < 150.0, "implausible disk temp {t}");
            }
        }
        // NVMe drives expose hwmon temps on real hardware, but VMs and some
        // controllers report none (or the -273 °C "unavailable" sentinel,
        // which the sampler filters out) — exposure is best-effort, so only
        // plausibility is asserted (above); presence is not guaranteed.
    }

    #[test]
    fn rapl_watts_converts_energy_delta() {
        // 25 J (= 25e6 µJ) over 1 s -> 25 W
        let w = rapl_watts(0, 25_000_000, 1_000_000_000, 1.0).unwrap();
        assert!((w - 25.0).abs() < 0.01);
    }

    #[test]
    fn rapl_watts_handles_counter_wrap() {
        // counter wrapped past max between samples
        let max = 1000;
        let w = rapl_watts(900, 200, max, 1.0).unwrap();
        assert!((w - 300e-6).abs() < 1e-9); // 300 µJ in 1 s
    }

    #[test]
    fn scan_psu_parses_a_fake_msipsu_tree() {
        let root = std::env::temp_dir().join(format!("syskamling-psu-test-{}", std::process::id()));
        let hw = root.join("hwmon9");
        fs::create_dir_all(&hw).unwrap();
        fs::write(hw.join("name"), "msipsu\n").unwrap();
        fs::write(hw.join("power1_input"), "578000000\n").unwrap(); // 578 W
        fs::write(hw.join("power1_label"), "power total\n").unwrap();
        fs::write(hw.join("in0_input"), "210500\n").unwrap(); // 210.5 V AC in
        fs::write(hw.join("curr1_input"), "44250\n").unwrap(); // 44.25 A
        fs::write(hw.join("curr1_label"), "curr +12v\n").unwrap();
        fs::write(hw.join("in1_input"), "11750\n").unwrap(); // 11.75 V
        fs::write(hw.join("fan1_input"), "878\n").unwrap();
        fs::write(hw.join("temp1_input"), "48000\n").unwrap();
        // a non-PSU hwmon dir must be ignored
        let other = root.join("hwmon5");
        fs::create_dir_all(&other).unwrap();
        fs::write(other.join("name"), "k10temp\n").unwrap();

        let p = scan_psu(root.to_str().unwrap()).expect("msipsu dir must be found");
        assert!((p.power_w - 578.0).abs() < 0.01);
        assert!((p.input_v.unwrap() - 210.5).abs() < 0.01);
        assert_eq!(p.fan_rpm, Some(878));
        assert!((p.temp_c.unwrap() - 48.0).abs() < 0.01);
        assert_eq!(p.rails.len(), 1);
        let r = &p.rails[0];
        assert_eq!(r.label, "+12v");
        assert!((r.volts.unwrap() - 11.75).abs() < 0.01);
        assert!((r.amps.unwrap() - 44.25).abs() < 0.01);
        assert!((r.watts.unwrap() - 11.75 * 44.25).abs() < 0.01);
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn scan_psu_without_driver_is_none() {
        let root =
            std::env::temp_dir().join(format!("syskamling-psu-empty-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        assert!(scan_psu(root.to_str().unwrap()).is_none());
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn live_sample_psu_is_plausible_when_present() {
        let mut s = Sampler::default();
        s.sample();
        std::thread::sleep(Duration::from_millis(120));
        let b = s.sample();
        if let Some(p) = &b.psu {
            assert!(
                p.power_w > 0.0 && p.power_w < 3000.0,
                "implausible PSU draw {}",
                p.power_w
            );
            for r in &p.rails {
                if let Some(w) = r.watts {
                    assert!((0.0..3000.0).contains(&w), "implausible rail wattage {w}");
                }
            }
            if let Some(t) = p.temp_c {
                assert!((0.0..120.0).contains(&t), "implausible PSU temp {t}");
            }
        }
        // RAPL domains, when exposed, must carry sane names
        for d in &b.rapl {
            assert!(!d.name.is_empty());
            if let Some(w) = d.watts {
                assert!((0.0..1000.0).contains(&w), "implausible RAPL wattage {w}");
            }
        }
    }

    #[test]
    fn grant_rapl_in_flips_counters_to_world_readable() {
        use std::os::unix::fs::PermissionsExt;
        let root =
            std::env::temp_dir().join(format!("syskamling-rapl-grant-{}", std::process::id()));
        fs::remove_dir_all(&root).ok();
        let dom = root.join("fake-rapl:0");
        fs::create_dir_all(&dom).unwrap();
        fs::write(dom.join("energy_uj"), "123").unwrap();
        fs::set_permissions(dom.join("energy_uj"), fs::Permissions::from_mode(0o600)).unwrap();
        // a dir without ':' carries no counter and must be skipped
        fs::create_dir_all(root.join("fake-rapl")).unwrap();
        let done = grant_rapl_in(&root).expect("grant must succeed on a fake tree");
        assert_eq!(done.len(), 1, "only the domain counter may be granted");
        let mode = fs::metadata(dom.join("energy_uj"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o444);
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn grant_rapl_in_without_counters_errors() {
        let root =
            std::env::temp_dir().join(format!("syskamling-rapl-none-{}", std::process::id()));
        fs::remove_dir_all(&root).ok();
        fs::create_dir_all(&root).unwrap();
        assert!(
            grant_rapl_in(&root).is_err(),
            "an empty powercap tree must error, not silently succeed"
        );
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn sensor_group_classifies_common_drivers() {
        assert_eq!(sensor_group("k10temp"), "cpu");
        assert_eq!(sensor_group("coretemp"), "cpu");
        assert_eq!(sensor_group("amdgpu"), "gpu");
        assert_eq!(sensor_group("nvidia"), "gpu");
        assert_eq!(sensor_group("nvme"), "nvme");
        assert_eq!(sensor_group("hidpp_battery_0"), "other");
        assert_eq!(sensor_group("mt7925_phy0"), "other");
    }
}
