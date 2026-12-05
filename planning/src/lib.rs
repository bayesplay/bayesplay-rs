//! Evidence classification for Bayes factor study planning.

mod conclusions;
mod error;
mod evidence;
mod rates;
mod rng;
mod study;

pub use conclusions::Conclusions;
pub use error::PlanningError;
pub use evidence::Support;
pub use rates::{PlannedRates, planned_rates};
pub use rng::Rng;
pub use study::{PlannedStudy, conclusions};
