use super::{Clip, CompileError, thin, validate_tolerance};
use crate::{
    profile::{Profile, ProfileSpec, TrackMask},
    rig::TICK_HZ,
};
use glam::{Quat, Vec4};
use gltf::{
    binary::{Glb, Header},
    json::{
        Accessor, Animation, Asset, Buffer, Index, Node, Root, Scene,
        accessor::{ComponentType, GenericComponentType, Type},
        animation::{Channel, Interpolation, Property, Sampler, Target},
        buffer::View,
        validation::{Checked::Valid, USize64},
    },
};
use serde::Serialize;
use serde_json::{Map, Value};
use std::{borrow::Cow, collections::BTreeMap, error::Error};

#[derive(Serialize)]
struct VrmaNodeRef {
    node: Index<Node>,
}

#[derive(Serialize)]
struct VrmaExpressions<'a> {
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    preset: BTreeMap<&'a str, VrmaNodeRef>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    custom: BTreeMap<&'a str, VrmaNodeRef>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct VrmaHumanoid {
    human_bones: BTreeMap<&'static str, VrmaNodeRef>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct VrmaExtension<'a> {
    spec_version: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    expressions: Option<VrmaExpressions<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    humanoid: Option<VrmaHumanoid>,
}

#[derive(Clone, Copy, Serialize)]
#[serde(untagged)]
enum Motion3Segment {
    Kind(u8),
    Scalar(f64),
}

#[derive(Serialize)]
#[serde(rename_all = "PascalCase")]
pub struct Motion3Curve<'a> {
    target: &'static str,
    id: &'a str,
    segments: Vec<Motion3Segment>,
}

#[derive(Serialize)]
#[serde(rename_all = "PascalCase")]
pub struct Motion3Meta {
    duration: f64,
    fps: u32,
    #[serde(rename = "Loop")]
    is_loop: bool,
    are_beziers_restricted: bool,
    curve_count: usize,
    total_segment_count: usize,
    total_point_count: usize,
    user_data_count: usize,
    total_user_data_size: usize,
    fade_in_time: f64,
    fade_out_time: f64,
}

#[derive(Serialize)]
#[serde(rename_all = "PascalCase")]
pub struct Motion3<'a> {
    version: u32,
    meta: Motion3Meta,
    curves: Vec<Motion3Curve<'a>>,
    user_data: [(); 0],
}

struct Track<'a> {
    id: &'a str,
    range: f32,
    values: Vec<f32>,
}

impl Track<'_> {
    fn error(&self, a: usize, b: usize, i: usize) -> f32 {
        let start = f64::from(self.values[a]);
        let end = f64::from(self.values[b]);
        let interpolated = start + (end - start) * (i - a) as f64 / (b - a) as f64;
        ((interpolated - f64::from(self.values[i])).abs() / f64::from(self.range)) as f32
    }
}

fn shared_keys(tracks: &[Track<'_>], frames: usize, tolerance: f32) -> Vec<usize> {
    thin(
        frames,
        tolerance,
        |_| false,
        |a, b, i| {
            tracks
                .iter()
                .map(|track| track.error(a, b, i))
                .fold(0.0, f32::max)
        },
    )
}

impl Clip {
    fn tracks<'a>(
        &self,
        profile: &'a Profile,
        mask: TrackMask,
    ) -> Result<Vec<Track<'a>>, CompileError> {
        let mut tracks: Vec<_> = profile
            .mappings()
            .iter()
            .enumerate()
            .filter(|(_, m)| mask.contains(m.track))
            .map(|(i, m)| {
                (
                    i,
                    Track {
                        id: &m.id,
                        range: (m.max - m.min).max(1e-6),
                        values: Vec::with_capacity(self.frames.len()),
                    },
                )
            })
            .collect();
        if tracks.is_empty() {
            return Err(CompileError("no active destination tracks"));
        }
        let mut output = vec![0.0; profile.mappings().len()];
        for &frame in &self.frames {
            profile
                .apply_animator(frame, mask, &mut output)
                .expect("output has one slot per profile mapping");
            for (i, track) in &mut tracks {
                track.values.push(output[*i]);
            }
        }
        Ok(tracks.into_iter().map(|(_, track)| track).collect())
    }

    /// Serializes Cubism v3 parameter curves, with linear segments.
    pub fn motion3_document<'a>(
        &self,
        profile: &'a Profile,
        mask: TrackMask,
        tolerance: f32,
    ) -> Result<Motion3<'a>, CompileError> {
        validate_tolerance(tolerance)?;
        let mut curves = Vec::new();
        let mut segments_count = 0;
        let mut points = 0;
        let tracks = self.tracks(profile, mask)?;
        // Keeping the same key times preserves linear bounds on coupled tracks.
        let indices = shared_keys(&tracks, self.frames.len(), tolerance);
        for track in tracks {
            segments_count += indices.len() - 1;
            points += indices.len();
            let mut segments = Vec::with_capacity(2 + (indices.len() - 1) * 3);
            segments.push(Motion3Segment::Kind(0));
            segments.push(Motion3Segment::Scalar(f64::from(track.values[0])));
            for &index in &indices[1..] {
                segments.push(Motion3Segment::Kind(0));
                segments.push(Motion3Segment::Scalar(self.frames[index].seconds()));
                segments.push(Motion3Segment::Scalar(f64::from(track.values[index])));
            }
            curves.push(Motion3Curve {
                target: "Parameter",
                id: track.id,
                segments,
            });
        }
        Ok(Motion3 {
            version: 3,
            meta: Motion3Meta {
                duration: self.duration_seconds(),
                fps: TICK_HZ,
                is_loop: false,
                are_beziers_restricted: true,
                curve_count: curves.len(),
                total_segment_count: segments_count,
                total_point_count: points,
                user_data_count: 0,
                total_user_data_size: 0,
                fade_in_time: 0.0,
                fade_out_time: 0.0,
            },
            curves,
            user_data: [],
        })
    }

    /// Serializes Cubism v3 parameter curves, with linear segments.
    pub fn motion3(
        &self,
        profile: &Profile,
        mask: TrackMask,
        tolerance: f32,
    ) -> Result<Value, CompileError> {
        Ok(
            serde_json::to_value(self.motion3_document(profile, mask, tolerance)?)
                .expect("Motion3 serialization is infallible"),
        )
    }

    /// Exports GLB with VRMC_vrm_animation 1.0. `head.pitch` and `head.yaw` are
    /// degrees, and all other destination IDs name standard or custom expressions.
    pub fn vrma(
        &self,
        profile: &Profile,
        mask: TrackMask,
        tolerance: f32,
    ) -> Result<Vec<u8>, Box<dyn Error>> {
        validate_tolerance(tolerance)?;
        if profile.mappings() == ProfileSpec::vrm0().mappings {
            return Err(
                CompileError("VRMA requires a VRM 1.0 profile; use the vrm1 preset").into(),
            );
        }
        let (head, mut expressions): (Vec<_>, Vec<_>) = self
            .tracks(profile, mask)?
            .into_iter()
            .partition(|track| matches!(track.id, "head.pitch" | "head.yaw"));
        let mut gltf = Gltf::default();
        let mut preset = BTreeMap::new();
        let mut custom = BTreeMap::new();
        if !expressions.is_empty() {
            for track in &mut expressions {
                if matches!(track.id, "lookUp" | "lookDown" | "lookLeft" | "lookRight") {
                    return Err(CompileError("VRMA does not allow gaze as an expression").into());
                }
                track.range = track.range.min(1.0);
                for value in &mut track.values {
                    *value = value.clamp(0.0, 1.0);
                }
            }
            let keys = shared_keys(&expressions, self.frames.len(), tolerance);
            let times = self.times(&keys)?;
            let input = gltf.time_accessor(&times);
            for track in expressions {
                let id = track.id;
                let node = gltf.root_node(id);
                let values = keys.iter().flat_map(|&i| [track.values[i], 0.0, 0.0]);
                let output = gltf.accessor(values, times.len(), Type::Vec3, None);
                gltf.channel(node, Property::Translation, input, output);
                let table = match id {
                    "aa" | "ih" | "ou" | "ee" | "oh" | "happy" | "angry" | "sad" | "relaxed"
                    | "surprised" | "blink" | "blinkLeft" | "blinkRight" | "neutral" => &mut preset,
                    _ => &mut custom,
                };
                table.insert(id, VrmaNodeRef { node });
            }
        }
        let expressions = (!preset.is_empty() || !custom.is_empty())
            .then_some(VrmaExpressions { preset, custom });
        let mut humanoid = None;
        if !head.is_empty() {
            let pitch = head.iter().find(|track| track.id == "head.pitch");
            let yaw = head.iter().find(|track| track.id == "head.yaw");
            let angles = |track: Option<&Track<'_>>, i: usize| {
                track.map_or(0.0, |t| t.values[i].clamp(-90.0, 90.0))
            };
            let rotations: Vec<_> = (0..self.frames.len())
                .map(|i| {
                    Quat::from_rotation_y(angles(yaw, i).to_radians())
                        * Quat::from_rotation_x(angles(pitch, i).to_radians())
                })
                .collect();
            // A quaternion error bound avoids dropping keys when both axes move together.
            let indices = thin(
                rotations.len(),
                tolerance * 2.0,
                |_| false,
                |a, b, i| {
                    let mix = (i - a) as f32 / (b - a) as f32;
                    let interpolated = rotations[a].slerp(rotations[b], mix);
                    (Vec4::from_array(interpolated.to_array())
                        - Vec4::from_array(rotations[i].to_array()))
                    .length()
                },
            );
            let times = self.times(&indices)?;
            let (head, bones) = gltf.humanoid();
            humanoid = Some(VrmaHumanoid { human_bones: bones });
            let input = gltf.time_accessor(&times);
            let output = gltf.accessor(
                indices.iter().flat_map(|&i| rotations[i].to_array()),
                times.len(),
                Type::Vec4,
                None,
            );
            gltf.channel(head, Property::Rotation, input, output);
        }
        gltf.glb(VrmaExtension {
            spec_version: "1.0",
            expressions,
            humanoid,
        })
    }

    fn times(&self, indices: &[usize]) -> Result<Vec<f32>, CompileError> {
        let times: Vec<_> = indices
            .iter()
            .map(|&i| self.frames[i].seconds() as f32)
            .collect();
        if times.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(CompileError(
                "clip exceeds glTF's float32 key time precision",
            ));
        }
        Ok(times)
    }
}

#[derive(Default)]
struct Gltf {
    document: Root,
    binary: Vec<u8>,
    roots: Vec<Index<Node>>,
    samplers: Vec<Sampler>,
    channels: Vec<Channel>,
}

impl Gltf {
    fn root_node(&mut self, name: &str) -> Index<Node> {
        let index = self.document.push(Node {
            name: Some(name.into()),
            ..Default::default()
        });
        self.roots.push(index);
        index
    }

    fn accessor(
        &mut self,
        values: impl IntoIterator<Item = f32>,
        count: usize,
        kind: Type,
        range: Option<[f32; 2]>,
    ) -> Index<Accessor> {
        let offset = self.binary.len();
        self.binary
            .extend(values.into_iter().flat_map(f32::to_le_bytes));
        let view = self.document.push(View {
            buffer: Index::new(0),
            byte_length: USize64((self.binary.len() - offset) as u64),
            byte_offset: Some(USize64(offset as u64)),
            byte_stride: None,
            name: None,
            target: None,
            extensions: None,
            extras: Default::default(),
        });
        self.document.push(Accessor {
            buffer_view: Some(view),
            byte_offset: None,
            count: USize64(count as u64),
            component_type: Valid(GenericComponentType(ComponentType::F32)),
            type_: Valid(kind),
            min: range.map(|[min, _]| {
                serde_json::to_value([min]).expect("finite float array serializes")
            }),
            max: range.map(|[_, max]| {
                serde_json::to_value([max]).expect("finite float array serializes")
            }),
            normalized: false,
            sparse: None,
            name: None,
            extensions: None,
            extras: Default::default(),
        })
    }

    fn time_accessor(&mut self, times: &[f32]) -> Index<Accessor> {
        self.accessor(
            times.iter().copied(),
            times.len(),
            Type::Scalar,
            Some([times[0], times[times.len() - 1]]),
        )
    }

    fn channel(
        &mut self,
        node: Index<Node>,
        path: Property,
        input: Index<Accessor>,
        output: Index<Accessor>,
    ) {
        let sampler = Index::push(
            &mut self.samplers,
            Sampler {
                input,
                output,
                interpolation: Valid(Interpolation::Linear),
                extensions: None,
                extras: Default::default(),
            },
        );
        self.channels.push(Channel {
            sampler,
            target: Target {
                node,
                path: Valid(path),
                extensions: None,
                extras: Default::default(),
            },
            extensions: None,
            extras: Default::default(),
        });
    }

    fn humanoid(&mut self) -> (Index<Node>, BTreeMap<&'static str, VrmaNodeRef>) {
        // VRM axes, required joints, and a metre-scale T pose.
        let skeleton = [
            ("hips", [0.0, 0.9, 0.0], None),
            ("spine", [0.0, 0.24, 0.0], Some(0)),
            ("head", [0.0, 0.42, 0.0], Some(1)),
            ("leftUpperArm", [0.20, 0.28, 0.0], Some(1)),
            ("leftLowerArm", [0.27, 0.0, 0.0], Some(3)),
            ("leftHand", [0.24, 0.0, 0.0], Some(4)),
            ("rightUpperArm", [-0.20, 0.28, 0.0], Some(1)),
            ("rightLowerArm", [-0.27, 0.0, 0.0], Some(6)),
            ("rightHand", [-0.24, 0.0, 0.0], Some(7)),
            ("leftUpperLeg", [0.095, -0.03, 0.0], Some(0)),
            ("leftLowerLeg", [0.0, -0.40, 0.0], Some(9)),
            ("leftFoot", [0.0, -0.40, 0.05], Some(10)),
            ("rightUpperLeg", [-0.095, -0.03, 0.0], Some(0)),
            ("rightLowerLeg", [0.0, -0.40, 0.0], Some(12)),
            ("rightFoot", [0.0, -0.40, 0.05], Some(13)),
        ];
        let indices = skeleton.map(|(name, translation, _)| {
            self.document.push(Node {
                name: Some(name.into()),
                translation: Some(translation),
                ..Default::default()
            })
        });
        self.roots.push(indices[0]);
        for (&(_, _, parent), index) in skeleton.iter().zip(indices) {
            if let Some(parent) = parent {
                self.document.nodes[indices[parent].value()]
                    .children
                    .get_or_insert_with(Vec::new)
                    .push(index);
            }
        }
        let bones = skeleton
            .iter()
            .zip(indices)
            .map(|(&(name, _, _), node)| (name, VrmaNodeRef { node }))
            .collect();
        (indices[2], bones)
    }

    fn glb(mut self, extension: VrmaExtension<'_>) -> Result<Vec<u8>, Box<dyn Error>> {
        const EXTENSION: &str = "VRMC_vrm_animation";
        self.document.asset = Asset {
            generator: Some("Pyoko".into()),
            ..Default::default()
        };
        self.document.scene = Some(self.document.push(Scene {
            nodes: self.roots,
            name: None,
            extensions: None,
            extras: Default::default(),
        }));
        self.document.extensions_used.push(EXTENSION.into());
        self.document.extensions = Some(gltf::json::extensions::Root {
            others: Map::from_iter([(EXTENSION.into(), serde_json::to_value(extension)?)]),
        });
        self.document.push(Buffer {
            byte_length: USize64(self.binary.len() as u64),
            name: None,
            uri: None,
            extensions: None,
            extras: Default::default(),
        });
        self.document.push(Animation {
            name: Some("Pyoko performance".into()),
            samplers: self.samplers,
            channels: self.channels,
            extensions: None,
            extras: Default::default(),
        });
        let json = serde_json::to_vec(&self.document)?;
        let length =
            u32::try_from(28 + (json.len() as u64).next_multiple_of(4) + self.binary.len() as u64)?;
        Ok(Glb {
            header: Header {
                magic: *b"glTF",
                version: 2,
                length,
            },
            json: Cow::Owned(json),
            bin: Some(Cow::Owned(self.binary)),
        }
        .to_vec()?)
    }
}
