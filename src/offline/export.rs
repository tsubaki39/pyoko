use super::{Clip, CompileError, thin, validate_tolerance};
use crate::{
    profile::{Profile, TrackMask},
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
use serde_json::{Map, Value, json};
use std::{borrow::Cow, error::Error};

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
            profile.apply(frame, mask, &mut output);
            for (i, track) in &mut tracks {
                track.values.push(output[*i]);
            }
        }
        Ok(tracks.into_iter().map(|(_, track)| track).collect())
    }

    /// Serializes Cubism v3 parameter curves, with linear segments.
    pub fn motion3(
        &self,
        profile: &Profile,
        mask: TrackMask,
        tolerance: f32,
    ) -> Result<Value, CompileError> {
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
            let mut segments = vec![json!(0), json!(track.values[0])];
            for &index in &indices[1..] {
                segments.extend([
                    json!(0),
                    json!(self.frames[index].seconds()),
                    json!(track.values[index]),
                ]);
            }
            curves.push(json!({"Target":"Parameter","Id":track.id,"Segments":segments}));
        }
        Ok(json!({
            "Version": 3,
            "Meta": {
                "Duration": self.duration_seconds(), "Fps": TICK_HZ, "Loop": false,
                "AreBeziersRestricted": true, "CurveCount": curves.len(),
                "TotalSegmentCount": segments_count, "TotalPointCount": points,
                "UserDataCount": 0, "TotalUserDataSize": 0, "FadeInTime": 0.0, "FadeOutTime": 0.0
            },
            "Curves": curves,
            "UserData": []
        }))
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
        let (head, mut expressions): (Vec<_>, Vec<_>) = self
            .tracks(profile, mask)?
            .into_iter()
            .partition(|track| matches!(track.id, "head.pitch" | "head.yaw"));
        let mut gltf = Gltf::default();
        let mut extension = json!({"specVersion":"1.0"});
        let mut presets = Map::new();
        let mut custom = Map::new();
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
                    | "surprised" | "blink" | "blinkLeft" | "blinkRight" | "neutral" => {
                        &mut presets
                    }
                    _ => &mut custom,
                };
                table.insert(id.to_owned(), json!({"node":node}));
            }
        }
        if !presets.is_empty() || !custom.is_empty() {
            let mut expressions = Map::new();
            if !presets.is_empty() {
                expressions.insert("preset".into(), Value::Object(presets));
            }
            if !custom.is_empty() {
                expressions.insert("custom".into(), Value::Object(custom));
            }
            extension["expressions"] = Value::Object(expressions);
        }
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
            extension["humanoid"] = json!({"humanBones":bones});
            let input = gltf.time_accessor(&times);
            let output = gltf.accessor(
                indices.iter().flat_map(|&i| rotations[i].to_array()),
                times.len(),
                Type::Vec4,
                None,
            );
            gltf.channel(head, Property::Rotation, input, output);
        }
        gltf.glb(extension)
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
            min: range.map(|[min, _]| json!([min])),
            max: range.map(|[_, max]| json!([max])),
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

    fn humanoid(&mut self) -> (Index<Node>, Map<String, Value>) {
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
            .map(|(&(name, _, _), node)| (name.into(), json!({"node":node})))
            .collect();
        (indices[2], bones)
    }

    fn glb(mut self, extension: Value) -> Result<Vec<u8>, Box<dyn Error>> {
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
            others: Map::from_iter([(EXTENSION.into(), extension)]),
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
