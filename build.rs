fn main() {
    if std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
        let cuda_root = cuda_root();
        for path in [
            cuda_root.join("lib64"),
            cuda_root.join("targets/x86_64-linux/lib"),
        ] {
            if path.is_dir() {
                println!("cargo:rustc-link-search=native={}", path.display());
            }
        }

        println!("cargo:rerun-if-changed=src/cuda_kernels.cu");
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
    let object = std::path::Path::new(&out_dir).join("cuda_kernels.o");
    let archive = std::path::Path::new(&out_dir).join("libbb5_cuda_kernels.a");
    let nvcc = std::env::var_os("NVCC")
        .map(Into::into)
        .unwrap_or_else(|| cuda_root.join("bin/nvcc").into_os_string());

    let status = std::process::Command::new(nvcc)
        .args(["-c", "-Xcompiler", "-fPIC", "src/cuda_kernels.cu", "-o"])
        .arg(&object)
        .status()
        .expect("failed to invoke nvcc; install CUDA or set NVCC");
    assert!(status.success(), "nvcc failed to compile CUDA kernels");

    let status = std::process::Command::new("ar")
        .args(["crus"])
        .arg(&archive)
        .arg(&object)
        .status()
        .expect("failed to invoke ar for CUDA kernels");
    assert!(status.success(), "ar failed to archive CUDA kernels");

    println!(
        "cargo:rustc-link-search=native={}",
        std::path::Path::new(&out_dir).display()
    );
    println!("cargo:rustc-link-lib=static=bb5_cuda_kernels");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
