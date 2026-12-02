//! Per-character retargeting. Preparing a profile may allocate; applying one does not.

use crate::{
    Frame,
    rig::{AnimatorFrame, Parameter, jaw_open, unit},
};

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "offline", derive(clap::ValueEnum))]
#[cfg_attr(feature = "profiles", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "profiles", serde(rename_all = "snake_case"))]
pub enum Track {
    Mouth = 1,
    Face = 2,
    Body = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrackMask(u8);

impl TrackMask {
    pub const ALL: Self = Self(7);
    pub const NONE: Self = Self(0);

    #[must_use]
    pub const fn from_bits_truncate(bits: u8) -> Self {
        Self(bits & Self::ALL.0)
    }

    #[must_use]
    pub const fn with(self, track: Track) -> Self {
        Self(self.0 | track as u8)
    }

    #[must_use]
    pub const fn contains(self, track: Track) -> bool {
        self.0 & track as u8 != 0
    }
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "profiles", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "profiles", serde(deny_unknown_fields))]
pub struct Term {
    pub source: Parameter,
    pub scale: f32,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "profiles", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "profiles", serde(deny_unknown_fields))]
pub struct Mapping {
    pub id: String,
    pub track: Track,
    pub terms: Vec<Term>,
    pub offset: f32,
    pub min: f32,
    pub max: f32,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "profiles", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "profiles", serde(deny_unknown_fields))]
pub struct Coupling {
    pub target: String,
    pub driver: Parameter,
    /// Reduces the destination's upper bound by this fraction of its range at driver = 1.
    pub strength: f32,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "profiles", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "profiles", serde(deny_unknown_fields))]
pub struct SumLimit {
    pub targets: Vec<String>,
    /// Maximum sum of the positive values of these destinations.
    pub limit: f32,
}

/// Retargeting profile shared by Rust, C, and Web.
///
/// JSON requires `mappings`. Omitted `couplings` and `sum_limits` default to
/// empty arrays. Unknown fields are rejected.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "profiles", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "profiles", serde(deny_unknown_fields))]
pub struct ProfileSpec {
    pub mappings: Vec<Mapping>,
    #[cfg_attr(feature = "profiles", serde(default))]
    pub couplings: Vec<Coupling>,
    #[cfg_attr(feature = "profiles", serde(default))]
    pub sum_limits: Vec<SumLimit>,
}

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct ProfileError(String);

/// The output slice has fewer slots than the profile has destinations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
#[error("profile output requires {required} slots, but the slice has {provided}")]
pub struct ProfileOutputError {
    pub required: usize,
    pub provided: usize,
}

pub struct Profile {
    mappings: Vec<Mapping>,
    couplings: Vec<(usize, Parameter, f32)>,
    sum_limits: Vec<(Vec<usize>, f32)>,
}

impl Profile {
    #[cfg(feature = "profiles")]
    pub fn from_json(bytes: &[u8]) -> Result<Self, ProfileError> {
        Self::prepare(
            serde_json::from_slice(bytes).map_err(|error| ProfileError(error.to_string()))?,
        )
    }

    pub fn prepare(spec: ProfileSpec) -> Result<Self, ProfileError> {
        for (index, m) in spec.mappings.iter().enumerate() {
            if m.id.is_empty()
                || spec.mappings[..index].iter().any(|other| other.id == m.id)
                || ![m.min, m.max, m.offset].into_iter().all(|x| x.is_finite())
                || m.min > m.max
                || !(m.max - m.min).is_finite()
                || m.terms.iter().any(|term| !term.scale.is_finite())
            {
                return Err(ProfileError(format!(
                    "invalid or duplicate destination {:?}",
                    m.id
                )));
            }
        }
        let target = |id: &str| {
            spec.mappings
                .iter()
                .position(|m| m.id == id)
                .ok_or_else(|| ProfileError(format!("unknown coupling destination {id:?}")))
        };
        let mut couplings = Vec::new();
        for c in spec.couplings {
            if !(0.0..=1.0).contains(&c.strength) {
                return Err(ProfileError(format!(
                    "invalid coupling strength for {:?}",
                    c.target
                )));
            }
            couplings.push((target(&c.target)?, c.driver, c.strength));
        }
        let mut sum_limits = Vec::new();
        for group in spec.sum_limits {
            if !group.limit.is_finite() || group.limit < 0.0 || group.targets.is_empty() {
                return Err(ProfileError("invalid destination sum limit".into()));
            }
            let mut indices = Vec::new();
            for id in group.targets {
                let index = target(&id)?;
                if spec.mappings[index].min > 0.0 || indices.contains(&index) {
                    return Err(ProfileError(format!(
                        "invalid sum-limit destination {id:?}"
                    )));
                }
                indices.push(index);
            }
            sum_limits.push((indices, group.limit));
        }
        Ok(Self {
            mappings: spec.mappings,
            couplings,
            sum_limits,
        })
    }

    #[must_use]
    pub fn mappings(&self) -> &[Mapping] {
        &self.mappings
    }

    /// Retargets lip-sync estimates to mouth slots in mapping order.
    ///
    /// Returns an error before writing if the slice has fewer slots than the
    /// profile has destinations. Slots outside the mouth track are left untouched.
    pub fn apply(&self, frame: Frame, output: &mut [f32]) -> Result<(), ProfileOutputError> {
        let vowels = frame.vowels.map(unit);
        let seal = unit(frame.closure);
        let breath = unit(frame.breath);
        let jaw = jaw_open(unit(frame.voice), vowels, breath, seal);
        self.apply_sources(
            TrackMask::NONE.with(Track::Mouth),
            output,
            |parameter| match parameter {
                Parameter::JawOpen => jaw,
                Parameter::LipSeal => seal,
                Parameter::A => vowels[0],
                Parameter::I => vowels[1],
                Parameter::U => vowels[2],
                Parameter::E => vowels[3],
                Parameter::O => vowels[4],
                Parameter::Breath => breath,
                _ => 0.0,
            },
        )
    }

    /// Each destination occupies one output slot, in mapping order.
    /// Masked slots are left untouched.
    ///
    /// Returns an error before writing if the slice has fewer slots than the
    /// profile has destinations.
    pub fn apply_animator(
        &self,
        frame: AnimatorFrame,
        mask: TrackMask,
        output: &mut [f32],
    ) -> Result<(), ProfileOutputError> {
        self.apply_sources(mask, output, |parameter| frame.get(parameter))
    }

    fn apply_sources(
        &self,
        mask: TrackMask,
        output: &mut [f32],
        get: impl Fn(Parameter) -> f32,
    ) -> Result<(), ProfileOutputError> {
        let required = self.mappings.len();
        if output.len() < required {
            return Err(ProfileOutputError {
                required,
                provided: output.len(),
            });
        }
        let source = |parameter: Parameter| {
            let value = get(parameter);
            if value.is_finite() {
                value.clamp(parameter.min(), 1.0)
            } else {
                0.0
            }
        };
        for (m, value) in self.mappings.iter().zip(output.iter_mut()) {
            if mask.contains(m.track) {
                let result = m.terms.iter().fold(f64::from(m.offset), |sum, term| {
                    sum + f64::from(term.scale) * f64::from(source(term.source))
                });
                *value = (result as f32).clamp(m.min, m.max);
            }
        }
        for &(index, driver, strength) in &self.couplings {
            let m = &self.mappings[index];
            if mask.contains(m.track) {
                let driver = source(driver).max(0.0);
                let ceiling = m.max - (m.max - m.min) * strength * driver;
                output[index] = output[index].min(ceiling.max(m.min));
            }
        }
        for (indices, limit) in &self.sum_limits {
            let active = indices
                .iter()
                .copied()
                .filter(|&i| mask.contains(self.mappings[i].track));
            let total = active
                .clone()
                .map(|i| f64::from(output[i].max(0.0)))
                .sum::<f64>();
            if total > f64::from(*limit) {
                let scale = (f64::from(*limit) / total) as f32;
                for i in active {
                    output[i] -= output[i].max(0.0) * (1.0 - scale);
                }
            }
        }
        Ok(())
    }

    pub fn live2d() -> Self {
        Self::prepare(ProfileSpec::live2d()).expect("valid Cubism defaults")
    }

    /// Prepares the VRM 0.x retargeting preset.
    pub fn vrm0() -> Self {
        Self::prepare(ProfileSpec::vrm0()).expect("valid VRM 0.x defaults")
    }

    /// Prepares the VRM 1.0 retargeting preset.
    pub fn vrm1() -> Self {
        Self::prepare(ProfileSpec::vrm1()).expect("valid VRM 1.0 defaults")
    }
}

impl ProfileSpec {
    pub fn live2d() -> Self {
        use Parameter::*;
        use Track::*;
        let mappings = vec![
            mapping("ParamMouthOpenY", Mouth, &[(JawOpen, 1.0)], 0.0, 0.0, 1.0),
            mapping(
                "ParamMouthForm",
                Mouth,
                &[(I, 1.0), (E, 0.55), (U, -1.0), (O, -0.75), (Smile, 0.5)],
                0.0,
                -1.0,
                1.0,
            ),
            mapping(
                "ParamEyeLOpen",
                Face,
                &[(Blink, -1.0), (EyeWide, 0.12)],
                1.0,
                0.0,
                1.0,
            ),
            mapping(
                "ParamEyeROpen",
                Face,
                &[(Blink, -1.0), (EyeWide, 0.12)],
                1.0,
                0.0,
                1.0,
            ),
            mapping(
                "ParamBrowLY",
                Face,
                &[(BrowRaise, 1.0), (BrowFurrow, -0.65)],
                0.0,
                -1.0,
                1.0,
            ),
            mapping(
                "ParamBrowRY",
                Face,
                &[(BrowRaise, 1.0), (BrowFurrow, -0.65)],
                0.0,
                -1.0,
                1.0,
            ),
            mapping("ParamAngleY", Body, &[(HeadPitch, 30.0)], 0.0, -30.0, 30.0),
            mapping("ParamAngleX", Body, &[(HeadYaw, 30.0)], 0.0, -30.0, 30.0),
            mapping("ParamBreath", Body, &[(Breath, 1.0)], 0.0, 0.0, 1.0),
        ];
        Self {
            mappings,
            couplings: vec![Coupling {
                target: "ParamMouthOpenY".into(),
                driver: LipSeal,
                strength: 1.0,
            }],
            sum_limits: vec![],
        }
    }

    /// Returns the VRM 0.x retargeting preset.
    pub fn vrm0() -> Self {
        Self::vrm_with(["a", "i", "u", "e", "o"], "joy", false)
    }

    /// Returns the VRM 1.0 retargeting preset.
    pub fn vrm1() -> Self {
        Self::vrm_with(["aa", "ih", "ou", "ee", "oh"], "happy", true)
    }

    fn vrm_with(ids: [&str; 5], smile_id: &str, include_surprise: bool) -> Self {
        use Parameter::*;
        use Track::*;
        let mut mappings: Vec<_> = ids
            .into_iter()
            .zip(Parameter::VOWELS)
            .map(|(id, p)| mapping(id, Mouth, &[(p, 1.25)], 0.0, 0.0, 1.0))
            .collect();
        mappings.extend([
            mapping("blink", Face, &[(Blink, 1.0)], 0.0, 0.0, 1.0),
            mapping(smile_id, Face, &[(Smile, 1.0)], 0.0, 0.0, 1.0),
        ]);
        if include_surprise {
            mappings.push(mapping(
                "surprised",
                Face,
                &[(EyeWide, 0.8), (BrowRaise, 0.2)],
                0.0,
                0.0,
                1.0,
            ));
        }
        mappings.extend([
            mapping("head.pitch", Body, &[(HeadPitch, 22.5)], 0.0, -45.0, 45.0),
            mapping("head.yaw", Body, &[(HeadYaw, 22.5)], 0.0, -45.0, 45.0),
        ]);
        Self {
            mappings,
            couplings: ids
                .into_iter()
                .map(|id| Coupling {
                    target: id.into(),
                    driver: LipSeal,
                    strength: 1.0,
                })
                .collect(),
            sum_limits: vec![SumLimit {
                targets: ids.map(str::to_owned).into(),
                limit: 1.0,
            }],
        }
    }
}

fn mapping(
    id: &str,
    track: Track,
    terms: &[(Parameter, f32)],
    offset: f32,
    min: f32,
    max: f32,
) -> Mapping {
    Mapping {
        id: id.into(),
        track,
        offset,
        min,
        max,
        terms: terms
            .iter()
            .map(|&(source, scale)| Term { source, scale })
            .collect(),
    }
}
