import { Genkit } from "genkit";
import { type GenkitPlugin, genkitPlugin } from "genkit/plugin";
import { registerLocalModel } from "./model.js";
import { NAME } from "./constants.js";

type quantType = "fp32" | "fp16" | "q8" | "q4";
export type modelTypeSpecific = { name: string; dtype?: quantType };
interface LocalAIPluginOptions {
    device?: "webgpu" | "wasm" | "auto" | "cpu";
    dtype?: quantType;
    models?: Array<string | modelTypeSpecific>;
}

export function transformers(options?: LocalAIPluginOptions): GenkitPlugin {
    const { device = "auto", dtype = "q8", models = [] } = options || {};

    return genkitPlugin(NAME, async (ai: Genkit) => {
        for (const modelId of models) {
            registerLocalModel(ai, modelId, { device, dtype });
        }
    });
}
