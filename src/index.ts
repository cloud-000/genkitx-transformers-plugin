import { Genkit, z, modelActionMetadata, type ActionMetadata } from "genkit";
import { type GenkitPlugin, genkitPlugin } from "genkit/plugin";
import { type ActionType } from "genkit/registry";
import { registerLocalModel } from "./model.js";

interface LocalAIPluginOptions {
    device?: "webgpu" | "wasm" | "auto";
    dtype?: "fp32" | "fp16" | "q8" | "q4";
    models?: string[];
}

export function myPlugin(options?: LocalAIPluginOptions): GenkitPlugin {
    const { device = "auto", dtype = "q8", models = [] } = options || {};

    return genkitPlugin(
        "local-ai",
        // Initializer function (required): Registers actions defined upfront.
        async (ai: Genkit) => {
            for (const modelId of models) {
                registerLocalModel(ai, modelId, { device, dtype });
            }
            // ai.defineModel({ name: 'myPlugin/always-available-model', ... });
            // ai.defineEmbedder(/* ... */);
        },
        // Dynamic Action Resolver (optional): Defines actions on-demand.
        async (ai: Genkit, actionType: ActionType, actionName: string) => {
            if (actionType === "model" && actionName === "some-dynamic-model") {
                // ai.defineModel({ name: `myPlugin/${actionName}`, ... });
            }
        },
        // List Actions function (optional): Lists all potential actions.
        async (): Promise<ActionMetadata[]> => {
            return [];
        },
    );
}
