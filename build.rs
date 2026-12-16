// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

fn main() {
    if std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
        let cuda_root = cuda_root();
        for path in [
            cuda_root.join("lib64"),
            cuda_root.join("targets/x86_64-linux/lib"),
        ] {
            if path.is_dir() {
                println!("cargo:rustc-link-search=native={}", path.display());
                // cuBLAS of the build toolkit may not be on the loader path.
                println!("cargo:rustc-link-arg=-Wl,-rpath,{}", path.display());
            }
        }

        println!("cargo:rerun-if-changed=cuda");
        compile_cuda_kernels(&cuda_root);
        println!("cargo:rerun-if-env-changed=CUDA_PATH");
        println!("cargo:rerun-if-env-changed=CUDA_HOME");
        println!("cargo:rerun-if-env-changed=BB5_CUDA_ARCH");
        println!("cargo:rerun-if-env-changed=NVCC");
    }
}

fn cuda_root() -> std::path::PathBuf {
    if let Some(path) = std::env::var_os("CUDA_PATH").or_else(|| std::env::var_os("CUDA_HOME")) {
        return path.into();
    }

    // The system default toolkit first (CUDA 13, as BinaryBrain4 is built),
    // then explicit CUDA 13 / 12 installations.
    for path in [
        "/usr/local/cuda",
        "/usr/local/cuda-13",
        "/usr/local/cuda-12",
        "/usr/local/cuda-12.8",
    ] {
        if std::path::Path::new(path).is_dir() {
            return path.into();
        }
    }
    panic!("CUDA installation not found; set CUDA_PATH or CUDA_HOME");
}

fn compile_cuda_kernels(cuda_root: &std::path::Path) {
    let out_dir = std::env::var_os("OUT_DIR").expect("OUT_DIR is set by Cargo");
    let archive = std::path::Path::new(&out_dir).join("libbb5_cuda_kernels.a");
    let nvcc: std::ffi::OsString =
        std::env::var_os("NVCC").unwrap_or_else(|| cuda_root.join("bin/nvcc").into_os_string());

    // One translation unit per file in cuda/, mirroring src/cuda/kernels/*.rs.
    let mut sources: Vec<_> = std::fs::read_dir("cuda")
        .expect("cuda/ directory with CUDA sources is missing")
        .map(|entry| entry.expect("failed to read cuda/ directory").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "cu"))
        .collect();
    sources.sort();
    assert!(!sources.is_empty(), "no CUDA sources found in cuda/");

    // GPU architectures: machine code for every architecture the toolkit
    // supports plus PTX of the newest one (`-arch=all`, as BinaryBrain4's
    // setup.py), so that no PTX JIT is needed at run time. BB5_CUDA_ARCH
    // overrides it, e.g. `native` for faster local builds or `sm_120`.
    let arch = std::env::var("BB5_CUDA_ARCH").unwrap_or_else(|_| "all".into());

    // nvcc runs in parallel, one process per file.
    let jobs: Vec<_> = sources
        .iter()
        .map(|source| {
            let stem = source.file_stem().expect("CUDA source has a file name");
            let object = std::path::Path::new(&out_dir)
                .join(stem)
                .with_extension("o");
            let mut command = std::process::Command::new(&nvcc);
            command.args(["-c", "-Xcompiler", "-fPIC"]);
            command.arg(format!("-arch={arch}"));
            if stem == "lut" {
                // The per node LUT kernels reproduce the host (and
                // BinaryBrain4) float operation order bit for bit: no fused
                // multiply-add.
                command.arg("--fmad=false");
            }
            let child = command
                .arg(source)
                .arg("-o")
                .arg(&object)
                .spawn()
                .expect("failed to invoke nvcc; install CUDA or set NVCC");
            (source, object, child)
        })
        .collect();
    let mut objects = Vec::new();
    for (source, object, mut child) in jobs {
        let status = child.wait().expect("failed to wait for nvcc");
        assert!(
            status.success(),
            "nvcc failed to compile {}",
            source.display()
        );
        objects.push(object);
    }

    let _ = std::fs::remove_file(&archive);
    let status = std::process::Command::new("ar")
        .args(["crus"])
        .arg(&archive)
        .args(&objects)
        .status()
        .expect("failed to invoke ar for CUDA kernels");
    assert!(status.success(), "ar failed to archive CUDA kernels");

    println!(
        "cargo:rustc-link-search=native={}",
        std::path::Path::new(&out_dir).display()
    );
    println!("cargo:rustc-link-lib=static=bb5_cuda_kernels");
    // The CUDA runtime is linked statically, as nvcc (and BinaryBrain4) do by
    // default: the shared libcudart.so.13 JIT-compiles PTX at start up, which
    // breaks with a mismatched libnvidia-ptxjitcompiler (seen on WSL2).
    println!("cargo:rustc-link-lib=static=cudart_static");
    // cuBLAS is opened at run time (dlopen in cuda/models.cu), not linked.
    println!("cargo:rustc-link-lib=dylib=dl");
    println!("cargo:rustc-link-lib=dylib=rt");
    println!("cargo:rustc-link-lib=dylib=pthread");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
