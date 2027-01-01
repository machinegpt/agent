// Extension: jinx-host-adapter
// Bridge JINX file-IPC requests to the current Copilot CLI session.

import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { isAbsolute, join, resolve } from "node:path";
import { joinSession } from "@github/copilot-sdk/extension";

const sessionIdPattern = /^[a-z][a-z0-9]{2,31}$/;
const uvName = process.platform === "win32" ? "uv.exe" : "uv";

function uvFallbacks() {
    const candidates = [];
    if (process.env.UV_INSTALL_DIR) {
        candidates.push(resolve(process.env.UV_INSTALL_DIR, uvName));
    }
    candidates.push(
        join(homedir(), ".local", "bin", uvName),
        join(homedir(), ".cargo", "bin", uvName),
    );
    return candidates;
}

function runJinx(projectRoot, args, input) {
    if (typeof projectRoot !== "string" || !isAbsolute(projectRoot)) {
        throw new Error("project_root must be an absolute path");
    }
    const root = resolve(projectRoot);
    const uvArgs = [
        "run",
        "--managed-python",
        "--python",
        "3.15",
        "python",
        ".agent/jinx.py",
        "host-adapter",
        ...args,
    ];
    const options = {
        cwd: root,
        encoding: "utf8",
        input,
        maxBuffer: 8 * 1024 * 1024,
        timeout: 300_000,
        windowsHide: true,
    };
    let result = spawnSync(uvName, uvArgs, options);
    if (result.error?.code === "ENOENT") {
        for (const candidate of uvFallbacks()) {
            if (existsSync(candidate)) {
                result = spawnSync(candidate, uvArgs, options);
                if (result.error?.code !== "ENOENT") {
                    break;
                }
            }
        }
    }
    if (result.error) {
        throw new Error(`Could not run the JINX host adapter: ${result.error.message}`);
    }
    if (result.status !== 0) {
        const details = [result.stdout, result.stderr].filter(Boolean).join("\n");
        const status = result.status === null
            ? `was terminated${result.signal ? ` by ${result.signal}` : ""}`
            : `exited with code ${result.status}`;
        throw new Error(
            `JINX host adapter ${status}${details ? `:\n${details}` : ""}`,
        );
    }
    return result.stdout;
}

function sessionArgs(args) {
    if (typeof args.project_root !== "string" || !isAbsolute(args.project_root)) {
        throw new Error("project_root must be an absolute path");
    }
    if (!sessionIdPattern.test(args.session_id)) {
        throw new Error("session_id is not a valid JINX session ID");
    }
    if (
        args.ipc_dir !== undefined &&
        (typeof args.ipc_dir !== "string" || !isAbsolute(args.ipc_dir))
    ) {
        throw new Error("ipc_dir must be an absolute path when provided");
    }
    const root = resolve(args.project_root);
    const result = [
        "--project",
        root,
        "--session",
        args.session_id,
        "--ipc-dir",
        args.ipc_dir ? resolve(args.ipc_dir) : join(root, ".agent", "ipc"),
    ];
    return result;
}

const commonProperties = {
    project_root: {
        type: "string",
        description: "Absolute project root printed by or used to start this JINX session.",
    },
    session_id: {
        type: "string",
        pattern: "^[a-z][a-z0-9]{2,31}$",
        description: "Exact session ID from the current [JINX_SESSION] line.",
    },
    ipc_dir: {
        type: "string",
        description: "Optional absolute shared IPC directory when the JINX session uses one.",
    },
};

await joinSession({
    tools: [
        {
            name: "jinx_host_adapter_read_request",
            description:
                "Read the current pending llm_generate request for the exact JINX session. " +
                "Use the project root and session ID from [JINX_SESSION]. This does not execute tools " +
                "or attest host capabilities.",
            parameters: {
                type: "object",
                properties: commonProperties,
                required: ["project_root", "session_id"],
                additionalProperties: false,
            },
            handler: async (args) => {
                const options = sessionArgs(args);
                return runJinx(args.project_root, ["request", ...options]);
            },
        },
        {
            name: "jinx_host_adapter_submit_response",
            description:
                "Submit only the generated model content for the exact pending llm_generate request. " +
                "Pass the content string or content-block list, never host metadata or claimed tool receipts.",
            parameters: {
                type: "object",
                properties: {
                    ...commonProperties,
                    content: {
                        oneOf: [
                            { type: "string" },
                            {
                                type: "array",
                                items: { type: "object", additionalProperties: true },
                            },
                        ],
                        description: "The model-generated content blocks for the JINX response.",
                    },
                },
                required: ["project_root", "session_id", "content"],
                additionalProperties: false,
            },
            handler: async (args) => {
                const options = sessionArgs(args);
                return runJinx(
                    args.project_root,
                    ["response", ...options],
                    JSON.stringify({ content: args.content }),
                );
            },
        },
        {
            name: "jinx_host_adapter_drive_tools",
            description:
                "Validate and execute only the exact pending JINX tool_calls batch with the existing " +
                "host driver. Choose the explicit shell used to start this session. No result is invented.",
            parameters: {
                type: "object",
                properties: {
                    ...commonProperties,
                    shell: {
                        type: "string",
                        enum: ["bash", "powershell"],
                        description: "Explicit shell selected for this JINX run.",
                    },
                    timeout: {
                        type: "integer",
                        minimum: 1,
                        maximum: 86400,
                        description: "Maximum seconds for each bash_exec call.",
                    },
                },
                required: ["project_root", "session_id", "shell"],
                additionalProperties: false,
            },
            handler: async (args) => {
                const options = sessionArgs(args);
                options.push("--shell", args.shell);
                if (args.timeout !== undefined) {
                    options.push("--timeout", String(args.timeout));
                }
                return runJinx(args.project_root, ["drive", ...options]);
            },
        },
    ],
});
