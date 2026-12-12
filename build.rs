fn main() {
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let candidates = [
        std::env::var("CUDA_PATH")
            .ok()
            .map(|path| format!("{path}/lib64")),
        std::env::var("CUDA_HOME")
            .ok()
            .map(|path| format!("{path}/lib64")),
        Some("/usr/local/cuda/lib64".to_owned()),
        Some("/usr/local/cuda/targets/x86_64-linux/lib".to_owned()),
    ];

    for path in candidates.into_iter().flatten() {
        if std::path::Path::new(&path).is_dir() {
            println!("cargo:rustc-link-search=native={path}");
        }
    }

    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
}
