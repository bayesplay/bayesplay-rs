//! Evidence classification for Bayes factor study planning.

mod error;
mod evidence;
mod rng;

pub use error::PlanningError;
pub use evidence::Support;
pub use rng::Rng;
