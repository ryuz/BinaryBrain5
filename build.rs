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
    }
}

fn cuda_root() -> std::path::PathBuf {
    if let Some(path) = std::env::var_os("CUDA_PATH").or_else(|| std::env::var_os("CUDA_HOME")) {
        return path.into();
    }

    for path in [
        "/usr/local/cuda-12.8",
        "/usr/local/cuda-12.6",
        "/usr/local/cuda",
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

    let mut objects = Vec::new();
    for source in &sources {
        let stem = source.file_stem().expect("CUDA source has a file name");
        let object = std::path::Path::new(&out_dir)
            .join(stem)
            .with_extension("o");
        let mut command = std::process::Command::new(&nvcc);
        command.args(["-c", "-Xcompiler", "-fPIC"]);
        if stem == "lut" {
            // The per node LUT kernels reproduce the host (and BinaryBrain4)
            // float operation order bit for bit: no fused multiply-add.
            command.arg("--fmad=false");
        }
        let status = command
            .arg(source)
            .arg("-o")
            .arg(&object)
            .status()
            .expect("failed to invoke nvcc; install CUDA or set NVCC");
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
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
