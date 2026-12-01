//! Render-target sample count is pipeline state, not part of Metal's AIR signature.

use crate::reflect::{ResourceKind, ShaderReflection};
use crate::spirv_module::{load_bytes, Instruction, Operand};
use spirv::{
    BuiltIn, Capability, Decoration, Dim, ExecutionModel, ImageOperands, Op, StorageClass,
};
use std::collections::{HashMap, HashSet};

/// Derive a per-sample framebuffer-fetch variant of a translated fragment module.
///
/// The reflection must belong to `words`. Colour inputs are matched by their
/// `InputAttachmentIndex`, so descriptor relocation does not change the contract.
/// Each input becomes `SubpassData MS=1`, read at `SampleId`. The consumer must
/// enable sample-rate shading and ordered colour attachment access and bind the
/// multisampled source, rather than its resolve image. Descriptor reflection is
/// unchanged; this function's result explicitly represents the multisampled variant.
///
/// Returns an error for a mismatched interface or an input-read form this lowering
/// cannot preserve. The original module is never modified.
pub fn multisample_color_inputs(
    words: &[u32],
    reflection: &ShaderReflection,
) -> Result<Vec<u32>, String> {
    let expected: HashSet<_> = reflection
        .bindings
        .iter()
        .filter(|b| b.kind == ResourceKind::ColorInput)
        .map(|b| b.metal_index)
        .collect();
    if expected.is_empty() {
        return Err("multisample fetch requires reflected colour inputs".into());
    }
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut module = load_bytes(&bytes).map_err(|e| e.to_string())?;
    if module.entry_points.len() != 1
        || module.entry_points[0].operands.first()
            != Some(&Operand::ExecutionModel(ExecutionModel::Fragment))
    {
        return Err("multisample fetch requires one fragment entry point".into());
    }
    let inputs: HashMap<_, _> = module.annotations.iter().filter_map(|i| {
        match (i.class.opcode, i.operands.as_slice()) {
            (Op::Decorate, [Operand::IdRef(var), Operand::Decoration(Decoration::InputAttachmentIndex), Operand::LiteralBit32(index)]) => Some((*var, *index)),
            _ => None,
        }
    }).collect();
    if inputs.values().copied().collect::<HashSet<_>>() != expected {
        return Err("colour input reflection does not match the module".into());
    }
    let defs: HashMap<_, _> = module
        .types_global_values
        .iter()
        .filter_map(|i| i.result_id.map(|id| (id, i)))
        .collect();
    let mut image_types = HashSet::new();
    for var in inputs.keys() {
        let image = defs
            .get(var)
            .filter(|i| i.class.opcode == Op::Variable)
            .and_then(|i| i.result_type)
            .and_then(|id| defs.get(&id))
            .filter(|i| {
                i.class.opcode == Op::TypePointer
                    && i.operands.first()
                        == Some(&Operand::StorageClass(StorageClass::UniformConstant))
            })
            .and_then(|i| match i.operands.get(1) {
                Some(Operand::IdRef(id)) => defs.get(id),
                _ => None,
            })
            .filter(|i| {
                i.class.opcode == Op::TypeImage
                    && i.operands.get(1) == Some(&Operand::Dim(Dim::DimSubpassData))
                    && i.operands.get(4) == Some(&Operand::LiteralBit32(0))
            })
            .and_then(|i| i.result_id)
            .ok_or("unsupported colour input image type")?;
        image_types.insert(image);
    }
    let result_types: HashMap<_, _> = module
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .filter_map(|i| Some((i.result_id?, i.result_type?)))
        .collect();
    let mut reads = Vec::new();
    for (fi, f) in module.functions.iter().enumerate() {
        for (bi, b) in f.blocks.iter().enumerate() {
            for (ii, i) in b.instructions.iter().enumerate() {
                if i.class.opcode != Op::ImageRead {
                    continue;
                }
                let Some(Operand::IdRef(image)) = i.operands.first() else {
                    continue;
                };
                if !result_types
                    .get(image)
                    .is_some_and(|ty| image_types.contains(ty))
                {
                    continue;
                }
                if i.operands.len() != 2 {
                    return Err("unsupported colour input image operands".into());
                }
                reads.push((fi, bi, ii));
            }
        }
    }
    if reads.is_empty() {
        return Err("colour input module has no reads".into());
    }

    // Reuse an existing SampleId declaration when the AIR already requested it.
    let existing_sample = module.annotations.iter().find_map(|i| match (i.class.opcode, i.operands.as_slice()) {
        (Op::Decorate, [Operand::IdRef(var), Operand::Decoration(Decoration::BuiltIn), Operand::BuiltIn(BuiltIn::SampleId)]) => Some(*var),
        _ => None,
    });
    let (sample_var, sample_ty) = if let Some(var) = existing_sample {
        let ty = defs
            .get(&var)
            .and_then(|i| i.result_type)
            .and_then(|id| defs.get(&id))
            .and_then(|i| match i.operands.get(1) {
                Some(Operand::IdRef(id)) => Some(*id),
                _ => None,
            })
            .ok_or("invalid SampleId declaration")?;
        (var, ty)
    } else {
        let ty = module
            .types_global_values
            .iter()
            .find(|i| {
                i.class.opcode == Op::TypeInt
                    && i.operands == [Operand::LiteralBit32(32), Operand::LiteralBit32(1)]
            })
            .and_then(|i| i.result_id);
        let ty = ty.unwrap_or_else(|| {
            let id = module.fresh_id();
            module.types_global_values.push(Instruction::new(
                Op::TypeInt,
                None,
                Some(id),
                vec![Operand::LiteralBit32(32), Operand::LiteralBit32(1)],
            ));
            id
        });
        let ptr = module
            .types_global_values
            .iter()
            .find(|i| {
                i.class.opcode == Op::TypePointer
                    && i.operands
                        == [
                            Operand::StorageClass(StorageClass::Input),
                            Operand::IdRef(ty),
                        ]
            })
            .and_then(|i| i.result_id);
        let ptr = ptr.unwrap_or_else(|| {
            let id = module.fresh_id();
            module.types_global_values.push(Instruction::new(
                Op::TypePointer,
                None,
                Some(id),
                vec![
                    Operand::StorageClass(StorageClass::Input),
                    Operand::IdRef(ty),
                ],
            ));
            id
        });
        let var = module.fresh_id();
        module.types_global_values.push(Instruction::new(
            Op::Variable,
            Some(ptr),
            Some(var),
            vec![Operand::StorageClass(StorageClass::Input)],
        ));
        module.annotations.push(Instruction::new(
            Op::Decorate,
            None,
            None,
            vec![
                Operand::IdRef(var),
                Operand::Decoration(Decoration::BuiltIn),
                Operand::BuiltIn(BuiltIn::SampleId),
            ],
        ));
        module.entry_points[0].operands.push(Operand::IdRef(var));
        module.annotations.push(Instruction::new(
            Op::Decorate,
            None,
            None,
            vec![Operand::IdRef(var), Operand::Decoration(Decoration::Flat)],
        ));
        (var, ty)
    };
    for i in &mut module.types_global_values {
        if i.result_id.is_some_and(|id| image_types.contains(&id)) {
            i.operands[4] = Operand::LiteralBit32(1);
        }
    }
    // Reverse order keeps the collected instruction indices valid.
    for (fi, bi, ii) in reads.into_iter().rev() {
        let sample = module.fresh_id();
        let block = &mut module.functions[fi].blocks[bi];
        block.instructions[ii].operands.extend([
            Operand::ImageOperands(ImageOperands::SAMPLE),
            Operand::IdRef(sample),
        ]);
        block.instructions.insert(
            ii,
            Instruction::new(
                Op::Load,
                Some(sample_ty),
                Some(sample),
                vec![Operand::IdRef(sample_var)],
            ),
        );
    }
    if !module
        .capabilities
        .iter()
        .any(|i| i.operands == [Operand::Capability(Capability::SampleRateShading)])
    {
        module.capabilities.push(Instruction::new(
            Op::Capability,
            None,
            None,
            vec![Operand::Capability(Capability::SampleRateShading)],
        ));
    }
    Ok(module.assemble())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflected_colour_inputs_become_sample_id_reads() {
        let tmp = std::env::temp_dir().join(format!("m2v-ms-fetch-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        for (ty, name, index, has_sample) in [
            ("<4 x float>", "float4", 0, false),
            ("float", "float", 2, false),
            ("<4 x float>", "float4", 0, true),
            ("i32", "uint", 2, true),
        ] {
            let (sample_arg, sample_meta, body) = if has_sample {
                (", i32 %sample", ", !5", format!("%zero = icmp eq i32 %sample, 0\n%value = select i1 %zero, {ty} %prior, {ty} zeroinitializer\nret {ty} %value"))
            } else {
                ("", "", format!("ret {ty} %prior"))
            };
            let ll = format!(
                r#"
target triple = "spirv-unknown-vulkan1.2"
define {ty} @fetch({ty} %prior{sample_arg}) {{
entry:
  {body}
}}
!air.fragment = !{{!0}}
!0 = !{{ptr @fetch, !1, !3}}
!1 = !{{!2}}
!2 = !{{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"{name}"}}
!3 = !{{!4{sample_meta}}}
!4 = !{{i32 0, !"air.render_target", i32 {index}, i32 0, !"air.arg_type_name", !"{name}"}}
!5 = !{{i32 1, !"air.sample_id", !"air.arg_type_name", !"uint"}}
"#
            );
            let (bytes, mut reflection) = crate::translate_sanitized_native_reflected(
                &ll,
                crate::passes::Stage::Fragment,
                &tmp,
                Default::default(),
            )
            .unwrap();
            let words: Vec<_> = bytes
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            let variant = multisample_color_inputs(&words, &reflection).unwrap();
            let variant_bytes: Vec<_> = variant.iter().flat_map(|w| w.to_le_bytes()).collect();
            crate::tools::spirv_val_bytes(&variant_bytes, &tmp).unwrap();
            let asm = crate::disassemble(&variant_bytes).unwrap();
            assert!(asm.contains("OpCapability SampleRateShading"), "{asm}");
            assert!(asm.contains("SubpassData 0 0 1 2 Unknown"), "{asm}");
            assert_eq!(asm.matches("BuiltIn SampleId").count(), 1, "{asm}");
            assert!(
                asm.lines()
                    .any(|l| l.contains("OpImageRead") && l.contains("Sample")),
                "{asm}"
            );
            assert_eq!(
                crate::disassemble(&bytes)
                    .unwrap()
                    .contains("BuiltIn SampleId"),
                has_sample
            );
            reflection
                .bindings
                .retain(|b| b.kind != ResourceKind::ColorInput);
            assert!(multisample_color_inputs(&words, &reflection).is_err());
        }
        std::fs::remove_dir_all(tmp).unwrap();
    }
}
