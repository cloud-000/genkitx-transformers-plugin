import { genkit } from "genkit";
import { transformers } from "../src/index.js";

const ai = genkit({
    plugins: [
        transformers({
            models: [
                {
                    name: "onnx-community/SmolLM2-360M-Instruct-ONNX",
                },
            ],
            device: "cpu",
            dtype: "q8",
        }),
    ],
});

const response = await ai.generate({
    model: "transformers/onnx-community/SmolLM2-360M-Instruct-ONNX",
    messages: [
        {
            role: "system",
            content: [{ text: "You are a helpful assistant" }],
        },
        {
            role: "user",
            content: [{ text: "Hi" }],
        },
    ],
    config: {
        config: {
            temperature: 0.8,
        },
        chatMode: true,
    },
});

console.log(response.text);
