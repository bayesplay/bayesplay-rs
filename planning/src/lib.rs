//! Evidence classification for Bayes factor study planning.

mod conclusions;
mod error;
mod evidence;
mod rng;
mod study;

pub use conclusions::Conclusions;
pub use error::PlanningError;
pub use evidence::Support;
pub use rng::Rng;
pub use study::{PlannedStudy, conclusions};
