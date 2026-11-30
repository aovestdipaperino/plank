fn main() {
    println!("cargo:rerun-if-changed=src/metal_shim.m");
    println!("cargo:rerun-if-changed=src/shaders.metal");
    cc::Build::new()
        .file("src/metal_shim.m")
        .flag("-fobjc-arc")
        .flag("-O3")
        .compile("metal_shim");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=MetalPerformanceShaders");
}
