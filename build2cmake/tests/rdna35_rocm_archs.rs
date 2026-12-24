//! Verify that gfx1150 / gfx1151 survive HIP arch filtering and emit
//! `--offload-arch` flags for the corresponding ROCm code objects.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

const RDNA35_ARCHS: [&str; 2] = ["gfx1150", "gfx1151"];

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = env::temp_dir().join(format!("{prefix}-{}-{nanos}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn write_rdna35_kernel(dir: &Path) {
    fs::write(
        dir.join("build.toml"),
        r#"
[general]
name = "rdna35"
backends = ["rocm"]

[torch]
src = ["torch-ext/torch_binding.cpp"]

[kernel.rdna35]
backend = "rocm"
rocm-archs = ["gfx1150", "gfx1151"]
depends = ["torch"]
src = ["rdna35.cu"]
"#,
    )
    .expect("write build.toml");
}

fn generate_torch(kernel_dir: &Path) {
    let status = Command::new(env!("CARGO_BIN_EXE_build2cmake"))
        .args([
            "generate-torch",
            "build.toml",
            "--backend",
            "rocm",
            "--force",
        ])
        .current_dir(kernel_dir)
        .status()
        .expect("run build2cmake generate-torch");
    assert!(status.success(), "build2cmake generate-torch failed");
}

fn hip_supported_archs_from_cmake(cmake_lists: &str) -> Vec<String> {
    let line = cmake_lists
        .lines()
        .find(|line| line.contains("HIP_SUPPORTED_ARCHS"))
        .expect("generated CMakeLists.txt is missing HIP_SUPPORTED_ARCHS");
    let start = line.find('"').expect("HIP_SUPPORTED_ARCHS opening quote") + 1;
    let end = line.rfind('"').expect("HIP_SUPPORTED_ARCHS closing quote");
    line[start..end]
        .split(';')
        .filter(|arch| !arch.is_empty())
        .map(ToString::to_string)
        .collect()
}

#[test]
fn generated_cmake_lists_rdna35_hip_arches() {
    let dir = unique_temp_dir("kb-rdna35-generate");
    write_rdna35_kernel(&dir);
    generate_torch(&dir);

    let cmake_lists = fs::read_to_string(dir.join("CMakeLists.txt")).expect("read CMakeLists.txt");
    let supported = hip_supported_archs_from_cmake(&cmake_lists);
    for arch in RDNA35_ARCHS {
        assert!(
            supported
                .iter()
                .any(|supported_arch| supported_arch == arch),
            "HIP_SUPPORTED_ARCHS is missing {arch}: {supported:?}"
        );
    }

    assert!(
        cmake_lists.contains(r#"hip_archs_loose_intersection(rdna35_ARCHS "gfx1150;gfx1151""#),
        "generated kernel CMake does not request gfx1150/gfx1151:\n{cmake_lists}"
    );
    assert!(
        cmake_lists.contains("--offload-arch=${_ROCM_ARCH}"),
        "generated kernel CMake does not emit --offload-arch flags"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cmake_emits_gfx1150_and_gfx1151_offload_arch_flags() {
    let dir = unique_temp_dir("kb-rdna35-cmake");
    write_rdna35_kernel(&dir);
    generate_torch(&dir);

    let cmake_lists = fs::read_to_string(dir.join("CMakeLists.txt")).expect("read CMakeLists.txt");
    let supported = hip_supported_archs_from_cmake(&cmake_lists);
    let supported_cmake = supported.join(";");

    let script_path = dir.join("emit_offload_arch.cmake");
    fs::write(
        &script_path,
        format!(
            r#"
cmake_minimum_required(VERSION 3.16)
include("{utils}")

set(HIP_SUPPORTED_ARCHS "{supported}")
set(ENV{{PYTORCH_ROCM_ARCH}} "gfx1150;gfx1151")
override_gpu_arches(GPU_ARCHES HIP ${{HIP_SUPPORTED_ARCHS}})
set(ROCM_ARCHS ${{GPU_ARCHES}})

hip_archs_loose_intersection(rdna35_ARCHS "gfx1150;gfx1151" "${{ROCM_ARCHS}}")

set(OFFLOAD_FLAGS)
foreach(_ROCM_ARCH ${{rdna35_ARCHS}})
  list(APPEND OFFLOAD_FLAGS "--offload-arch=${{_ROCM_ARCH}}")
endforeach()

if(NOT "gfx1150" IN_LIST rdna35_ARCHS)
  message(FATAL_ERROR "gfx1150 missing from kernel arch intersection: ${{rdna35_ARCHS}}")
endif()
if(NOT "gfx1151" IN_LIST rdna35_ARCHS)
  message(FATAL_ERROR "gfx1151 missing from kernel arch intersection: ${{rdna35_ARCHS}}")
endif()
if(NOT "--offload-arch=gfx1150" IN_LIST OFFLOAD_FLAGS)
  message(FATAL_ERROR "missing --offload-arch=gfx1150 in ${{OFFLOAD_FLAGS}}")
endif()
if(NOT "--offload-arch=gfx1151" IN_LIST OFFLOAD_FLAGS)
  message(FATAL_ERROR "missing --offload-arch=gfx1151 in ${{OFFLOAD_FLAGS}}")
endif()

message(STATUS "RDNA35_OFFLOAD_FLAGS=${{OFFLOAD_FLAGS}}")
"#,
            utils = dir.join("cmake/utils.cmake").display(),
            supported = supported_cmake,
        ),
    )
    .expect("write cmake script");

    let output = Command::new("cmake")
        .args(["-P", script_path.to_str().expect("utf-8 path")])
        .output()
        .expect("run cmake -P");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "cmake arch emission failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("--offload-arch=gfx1150") || stdout.contains("--offload-arch=gfx1150"),
        "cmake output did not mention gfx1150 offload flag\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("--offload-arch=gfx1151") || stdout.contains("--offload-arch=gfx1151"),
        "cmake output did not mention gfx1151 offload flag\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cmake_drops_rdna35_when_missing_from_hip_supported_archs() {
    // Documents the original failure mode: an allow-list without gfx1150/gfx1151
    // yields an empty intersection and therefore no --offload-arch flags.
    let dir = unique_temp_dir("kb-rdna35-drop");
    write_rdna35_kernel(&dir);
    generate_torch(&dir);

    let script_path = dir.join("drop_offload_arch.cmake");
    fs::write(
        &script_path,
        format!(
            r#"
cmake_minimum_required(VERSION 3.16)
include("{utils}")

set(HIP_SUPPORTED_ARCHS "gfx906;gfx908;gfx90a;gfx942;gfx950;gfx1030;gfx1100;gfx1101;gfx1200;gfx1201")
set(ENV{{PYTORCH_ROCM_ARCH}} "gfx1150;gfx1151;gfx1100")
override_gpu_arches(GPU_ARCHES HIP ${{HIP_SUPPORTED_ARCHS}})
set(ROCM_ARCHS ${{GPU_ARCHES}})

hip_archs_loose_intersection(rdna35_ARCHS "gfx1150;gfx1151" "${{ROCM_ARCHS}}")
if(rdna35_ARCHS)
  message(FATAL_ERROR "expected empty intersection, got ${{rdna35_ARCHS}}")
endif()
"#,
            utils = dir.join("cmake/utils.cmake").display(),
        ),
    )
    .expect("write cmake script");

    let output = Command::new("cmake")
        .args(["-P", script_path.to_str().expect("utf-8 path")])
        .output()
        .expect("run cmake -P");
    assert!(
        output.status.success(),
        "legacy allow-list should drop gfx1150/gfx1151\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let _ = fs::remove_dir_all(&dir);
}
