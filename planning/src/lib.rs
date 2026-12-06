//! Evidence classification for Bayes factor study planning.

mod conclusions;
mod error;
mod evidence;
mod rates;
mod rng;
mod running_stats;
mod sequential;
mod study;

pub use conclusions::Conclusions;
pub use error::PlanningError;
pub use evidence::Support;
pub use rates::{PlannedRates, planned_rates};
pub use rng::Rng;
pub use running_stats::{RunningStats, one_sample_d, two_sample_d};
pub use sequential::{SequentialLooks, SequentialStudy, Stopped, Stopping, sequential_rates};
pub use study::{PlannedStudy, conclusions};
