//! Coded audio and video as MP4 and its relatives carry it.
//!
//! What a container has to know about the streams inside it, and nothing about
//! files: parameter sets, sync headers, the order frames are shown in, where a
//! track starts, and the sample description of every codec. No file is opened
//! here and nothing is decoded.
//!
//! `rivet-container` reads and writes whole files with it, `rivet-cmaf`
//! segments and playlists.

// Box and track writers take the box's fields one by one, as the spec lays them out.
#![allow(clippy::too_many_arguments)]

mod audio_info;

pub mod aac_asc;
pub mod ac3_sync;
pub mod annexb;
pub mod boxes;
pub mod dts_sync;
pub mod edit;
pub mod language;
pub mod mpeg_es;
pub mod nal_mux;
pub mod obu;
pub mod reorder;
pub mod sample_entry;
pub mod subtitle;
pub mod vpx;

pub use audio_info::AudioInfo;
