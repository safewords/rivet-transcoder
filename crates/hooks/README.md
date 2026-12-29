# rivet-hooks

What a user of **[rivet](https://github.com/safewords/rivet-transcoder)** plugs
into a job. Imported as `hooks`.

- **`Hook`**, and one trait for each kind (`SourceHook`, `DecodedFrameHook`,
  `ArtifactHook`, ...): called with an event, it answers with a verdict and
  notes. A verdict can stop the job.
- **`Hooks`**: the set a job carries, with a policy for each, and the job's
  session and `HookReport`.
- **`hooks::frame`, `hooks::audio`, `hooks::phash`**: views of a picture and of
  sound, and perceptual hashes, to build hooks from.
- **`SourceDigest`, `ArtifactDigest`, `PerceptualFingerprint`,
  `ActivityGate`**: hooks ready to use.

It runs no job. The engine that calls it is `rivet-transcoder`, where it is
`rivet::hooks`.

[How the crates fit together](https://github.com/safewords/rivet-transcoder/blob/develop/docs/crates.md)
