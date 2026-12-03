//! `rox --stats`: the exit summary, as readable text or as one JSON object.

use std::fmt::Write as _;
use std::time::Duration;

use clap::ValueEnum;

/// Output format of `--stats`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Default)]
pub enum StatsFormat {
    /// Readable summary on stderr
    #[default]
    Text,
    /// One JSON object on stderr
    Json,
}

/// What one run reports.
#[derive(Debug, Default)]
pub struct Summary {
    pub engine: &'static str,
    /// The settings profile and its overrides ([rox_cli::knobs::summary]).
    pub profile: String,
    pub wall: Duration,
    pub exit_code: u8,
    pub jit: Option<rox_cli::JitStats>,
    /// The legacy T2 engine's own report line.
    pub legacy: Option<String>,
}

fn ms(ns: u64) -> String {
    format!("{:.1} ms", ns as f64 / 1e6)
}

impl Summary {
    /// Render the summary in `format`, ending with a newline.
    pub fn render(&self, format: StatsFormat) -> String {
        match format {
            StatsFormat::Text => self.text(),
            StatsFormat::Json => self.json(),
        }
    }

    fn text(&self) -> String {
        let mut out = String::from("rox stats:\n");
        let mut line = |key: &str, value: String| {
            let _ = writeln!(out, "  {:<20} {value}", format!("{key}:"));
        };
        line("engine", self.engine.to_string());
        if !self.profile.is_empty() {
            line("profile", self.profile.clone());
        }
        line("wall time", format!("{:.3} s", self.wall.as_secs_f64()));
        line("exit status", self.exit_code.to_string());
        if let Some(stats) = &self.jit {
            line("blocks translated", stats.translated.to_string());
            line("translation time", ms(stats.translate_ns));
            if stats.thunks != 0 {
                line("native libc", format!("{} blocks", stats.thunks));
            }
            if stats.aot_loaded != 0 || stats.aot_images != 0 {
                line(
                    "cached blocks",
                    format!(
                        "{} ({} images, {} filtered)",
                        stats.aot_loaded, stats.aot_images, stats.aot_filtered
                    ),
                );
            }
            if self.engine == "t2" {
                line(
                    "T2 regions",
                    format!(
                        "{} ({} refused, {} profile windows, {} guest insns)",
                        stats.regions,
                        stats.regions_refused,
                        stats.region_windows,
                        stats.region_insts
                    ),
                );
                line("tier-up time", ms(stats.tier_ns));
            }
            line(
                "code cache",
                format!(
                    "{} KiB used of {} MiB ({} KiB translated, {} flushes)",
                    stats.code_bytes >> 10,
                    stats.code_capacity >> 20,
                    stats.code_bytes_total >> 10,
                    stats.code_flushes
                ),
            );
            line("blocks executed", stats.executed_blocks.to_string());
            line(
                "interpreter steps",
                format!("{} (+{} cold)", stats.t0_steps, stats.cold_steps),
            );
            if stats.invalidations != 0 {
                line(
                    "invalidations",
                    format!(
                        "{} ({} blocks)",
                        stats.invalidations, stats.invalidated_blocks
                    ),
                );
            }
            // Probe hits are only counted under ROX_JIT_VERBOSE (it costs a counter update on
            // every indirect branch); the misses that return to the dispatcher always are.
            if stats.chain_hits != 0 {
                line(
                    "indirect branches",
                    format!("{} hits, {} misses", stats.chain_hits, stats.chain_misses),
                );
            } else if stats.chain_misses != 0 {
                line("indirect misses", stats.chain_misses.to_string());
            }
            line("syscalls", stats.syscalls.to_string());
            line("signals", stats.signals.to_string());
            line(
                "threads",
                format!("{} ({} switches)", stats.threads, stats.thread_switches),
            );
            line("forks", stats.forks.to_string());
            line("execs", stats.execs.to_string());
        } else if let Some(report) = &self.legacy {
            line("t2-legacy", report.clone());
        } else {
            line(
                "signals",
                rox_linux_user::signal::DELIVERED
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .to_string(),
            );
            line(
                "note",
                "the interpreter keeps no translation statistics".into(),
            );
        }
        out
    }

    fn json(&self) -> String {
        let mut fields: Vec<(String, String)> = vec![
            ("engine".into(), format!("\"{}\"", self.engine)),
            ("wall_s".into(), format!("{:.6}", self.wall.as_secs_f64())),
            ("exit_status".into(), self.exit_code.to_string()),
        ];
        let mut num = |key: &str, value: u64| fields.push((key.into(), value.to_string()));
        if let Some(s) = &self.jit {
            num("translated", s.translated);
            num("translate_ns", s.translate_ns);
            num("aot_loaded", s.aot_loaded);
            num("regions", s.regions);
            num("regions_refused", s.regions_refused);
            num("region_windows", s.region_windows);
            num("region_insts", s.region_insts);
            num("thunks", s.thunks);
            num("tier_ns", s.tier_ns);
            num("code_bytes", s.code_bytes);
            num("code_bytes_total", s.code_bytes_total);
            num("code_capacity", s.code_capacity);
            num("code_flushes", s.code_flushes);
            num("executed_blocks", s.executed_blocks);
            num("t0_steps", s.t0_steps);
            num("cold_steps", s.cold_steps);
            num("invalidations", s.invalidations);
            num("invalidated_blocks", s.invalidated_blocks);
            num("indirect_exits", s.indirect_exits);
            num("chain_hits", s.chain_hits);
            num("chain_misses", s.chain_misses);
            num("syscalls", s.syscalls);
            num("signals", s.signals);
            num("threads", s.threads);
            num("thread_switches", s.thread_switches);
            num("forks", s.forks);
            num("execs", s.execs);
        } else {
            num(
                "signals",
                rox_linux_user::signal::DELIVERED.load(std::sync::atomic::Ordering::Relaxed),
            );
        }
        if !self.profile.is_empty() {
            let escaped = self.profile.replace('\\', "\\\\").replace('"', "\\\"");
            fields.push(("profile".into(), format!("\"{escaped}\"")));
        }
        if let Some(report) = &self.legacy {
            let escaped = report.replace('\\', "\\\\").replace('"', "\\\"");
            fields.push(("legacy_report".into(), format!("\"{escaped}\"")));
        }
        let body: Vec<String> = fields
            .iter()
            .map(|(key, value)| format!("\"{key}\":{value}"))
            .collect();
        format!("{{{}}}\n", body.join(","))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_and_json_carry_the_counters() {
        let summary = Summary {
            engine: "t2",
            profile: "performance".into(),
            wall: Duration::from_millis(1500),
            exit_code: 3,
            jit: Some(rox_cli::JitStats {
                translated: 12,
                regions: 2,
                syscalls: 7,
                execs: 1,
                code_bytes: 3 << 10,
                code_bytes_total: 9 << 10,
                code_capacity: 512 << 20,
                code_flushes: 2,
                ..Default::default()
            }),
            legacy: None,
        };
        let text = summary.render(StatsFormat::Text);
        assert!(text.contains("  engine:              t2\n"), "{text}");
        assert!(
            text.contains("  profile:             performance\n"),
            "{text}"
        );
        assert!(text.contains("blocks translated:   12"), "{text}");
        assert!(text.contains("T2 regions:          2 ("), "{text}");
        assert!(text.contains("execs:               1"), "{text}");
        assert!(
            text.contains("code cache:          3 KiB used of 512 MiB (9 KiB translated, 2 flushes)"),
            "{text}"
        );
        let json = summary.render(StatsFormat::Json);
        assert!(json.starts_with("{\"engine\":\"t2\",\"wall_s\":1.500000,\"exit_status\":3,"));
        assert!(json.contains("\"syscalls\":7"), "{json}");
        assert!(json.contains("\"profile\":\"performance\""), "{json}");
        assert!(json.contains("\"code_flushes\":2"), "{json}");
        assert!(json.ends_with("}\n"));
    }
}
