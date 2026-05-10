export async function detectBestDevice() {
    if (window) return navigator.gpu ? "webgpu" : "wasm";
    return "cpu";
}
