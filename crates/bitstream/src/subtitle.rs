//! Text subtitles as cues on a timeline, whatever file they came from.
//!
//! Cue timing is `(start, duration)` in the track's timescale. The operations
//! on [`SubtitleTrack`] are what a trim or a splice needs to re-base cues the
//! way the audio samples are re-based.

/// One text subtitle cue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubtitleCue {
    /// Start time in the track's `timescale` ticks.
    pub start: u64,
    /// On-screen duration in `timescale` ticks. Always ≥ 1.
    pub duration: u32,
    /// The cue text, already stripped of any markup the source format wrapped
    /// it in. UTF-8, may contain newlines.
    pub text: String,
}

impl SubtitleCue {
    /// Exclusive end time in the track's `timescale` ticks.
    #[must_use]
    pub fn end(&self) -> u64 {
        self.start + u64::from(self.duration)
    }
}

/// A text subtitle track extracted for passthrough.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubtitleTrack {
    /// Source format label, for reporting: `subrip` / `ass` / `webvtt` / `tx3g`.
    pub codec: String,
    /// Cues in presentation order.
    pub cues: Vec<SubtitleCue>,
    /// Ticks per second for `start` / `duration`.
    pub timescale: u32,
    /// ISO-639-2 language, or `"und"`.
    pub language: String,
}

/// The timescale every re-based track is normalised to: milliseconds, which is
/// what Matroska hands us and more than a subtitle needs.
pub const REBASE_TIMESCALE: u32 = 1_000;

impl SubtitleTrack {
    /// End time of the last cue, in `timescale` ticks — the track's duration.
    pub fn end_time(&self) -> u64 {
        self.cues.iter().map(SubtitleCue::end).max().unwrap_or(0)
    }

    /// Ticks for `seconds` on this track's timescale, rounded to nearest.
    #[must_use]
    pub fn ticks(&self, seconds: f64) -> u64 {
        (seconds.max(0.0) * f64::from(self.timescale.max(1))).round() as u64
    }

    /// The cues that overlap `[start, end)` (ticks), clipped to the window and
    /// moved so that `start` becomes 0 — the subtitle half of a trim. `None`
    /// for `end` keeps everything after `start`. A cue that straddles a bound
    /// is cut at the bound rather than dropped: the viewer still sees the
    /// words that were on screen when the kept range began.
    #[must_use]
    pub fn window(&self, start: u64, end: Option<u64>) -> SubtitleTrack {
        let cues = self
            .cues
            .iter()
            .filter_map(|c| {
                let s = c.start.max(start);
                let e = match end {
                    Some(end) => c.end().min(end),
                    None => c.end(),
                };
                (e > s).then(|| SubtitleCue {
                    start: s - start,
                    duration: (e - s).min(u64::from(u32::MAX)) as u32,
                    text: c.text.clone(),
                })
            })
            .collect();
        SubtitleTrack {
            cues,
            ..self.clone()
        }
    }

    /// Every cue moved later by `offset` ticks — placing a clip's cues on the
    /// joined timeline of a splice, where this clip starts at `offset`.
    #[must_use]
    pub fn shifted(&self, offset: u64) -> SubtitleTrack {
        let cues = self
            .cues
            .iter()
            .map(|c| SubtitleCue {
                start: c.start + offset,
                ..c.clone()
            })
            .collect();
        SubtitleTrack {
            cues,
            ..self.clone()
        }
    }

    /// The same cues expressed on another timescale, rounded to the nearest
    /// tick. A no-op when the timescales already agree.
    #[must_use]
    pub fn rescaled(&self, timescale: u32) -> SubtitleTrack {
        let timescale = timescale.max(1);
        if timescale == self.timescale {
            return self.clone();
        }
        let from = u128::from(self.timescale.max(1));
        let to = u128::from(timescale);
        let conv = |t: u64| ((u128::from(t) * to + from / 2) / from) as u64;
        let cues = self
            .cues
            .iter()
            .map(|c| {
                let start = conv(c.start);
                let end = conv(c.end());
                SubtitleCue {
                    start,
                    duration: end.saturating_sub(start).clamp(1, u64::from(u32::MAX)) as u32,
                    text: c.text.clone(),
                }
            })
            .collect();
        SubtitleTrack {
            cues,
            timescale,
            ..self.clone()
        }
    }

    /// Append `other`'s cues after this track's, converting them onto this
    /// track's timescale first. The caller has already shifted `other` onto
    /// the joined timeline; this only concatenates and re-sorts.
    pub fn append(&mut self, other: &SubtitleTrack) {
        let other = other.rescaled(self.timescale);
        self.cues.extend(other.cues);
        self.cues.sort_by_key(|c| c.start);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cue(start: u64, duration: u32, text: &str) -> SubtitleCue {
        SubtitleCue {
            start,
            duration,
            text: text.into(),
        }
    }

    fn track(cues: Vec<SubtitleCue>) -> SubtitleTrack {
        SubtitleTrack {
            codec: "subrip".into(),
            cues,
            timescale: 1_000,
            language: "eng".into(),
        }
    }

    #[test]
    fn window_keeps_overlapping_cues_clipped_and_rebased() {
        // Cues at [1,2), [3,5), [6,7) seconds; keep [2.5, 6.5).
        let t = track(vec![
            cue(1_000, 1_000, "a"),
            cue(3_000, 2_000, "b"),
            cue(6_000, 1_000, "c"),
        ]);
        let w = t.window(2_500, Some(6_500));
        // "a" ends before the window; "b" is inside and moves left by 2.5 s;
        // "c" straddles the end and is cut there.
        assert_eq!(w.cues, vec![cue(500, 2_000, "b"), cue(3_500, 500, "c")]);
        // A cue straddling the *start* keeps only its tail, from 0.
        let w = t.window(4_000, None);
        assert_eq!(w.cues, vec![cue(0, 1_000, "b"), cue(2_000, 1_000, "c")]);
        // An open window is the identity.
        assert_eq!(t.window(0, None), t);
    }

    #[test]
    fn shifted_moves_every_cue_and_nothing_else() {
        let t = track(vec![cue(0, 1_000, "a"), cue(5_000, 1_000, "b")]);
        let s = t.shifted(8_000);
        assert_eq!(
            s.cues,
            vec![cue(8_000, 1_000, "a"), cue(13_000, 1_000, "b")]
        );
        assert_eq!(
            (s.codec.as_str(), s.timescale, s.language.as_str()),
            ("subrip", 1_000, "eng")
        );
    }

    #[test]
    fn rescaled_rounds_to_the_nearest_tick_and_never_zeroes_a_cue() {
        // 600 Hz → 1000 Hz: tick 601 = 1001.67 ms → 1002.
        let t = SubtitleTrack {
            timescale: 600,
            ..track(vec![cue(601, 300, "a"), cue(1_200, 1, "b")])
        };
        let r = t.rescaled(1_000);
        assert_eq!(r.timescale, 1_000);
        assert_eq!(r.cues[0].start, 1_002);
        assert_eq!(r.cues[0].duration, 500);
        // A 1-tick cue at 600 Hz is 1.67 ms; it stays at least one tick.
        assert!(r.cues[1].duration >= 1);
        // Same timescale is the identity.
        assert_eq!(t.rescaled(600), t);
    }

    #[test]
    fn append_concatenates_on_one_timescale_in_time_order() {
        let mut a = track(vec![cue(0, 1_000, "a")]);
        // A second clip's track on a different timescale, already shifted.
        let b = SubtitleTrack {
            timescale: 90_000,
            ..track(vec![cue(180_000, 90_000, "b")])
        };
        a.append(&b);
        assert_eq!(a.cues, vec![cue(0, 1_000, "a"), cue(2_000, 1_000, "b")]);
        assert_eq!(a.timescale, 1_000);
    }

    #[test]
    fn ticks_rounds_seconds_on_the_track_timescale() {
        let t = track(Vec::new());
        assert_eq!(t.ticks(2.0), 2_000);
        assert_eq!(t.ticks(0.0005), 1);
        assert_eq!(t.ticks(-3.0), 0);
    }
}
