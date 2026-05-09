export async function detectBestDevice() {
    return navigator.gpu ? "webgpu" : "wasm";
}
