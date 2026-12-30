/**
 * TPM-MLX Playground Application Coordinator
 * Connects UI events, streaming text completion, image diffusion pipelines,
 * multi-session storage, and responsive sidebar.
 */

import { initTheme } from "./theme.js";
import { escapeHtml, formatMessageHtml, toggleThought } from "./markdown.js";
import { mountSplatViewer, disposeSplatViewer, pauseAllSplatViewers, resumeAllSplatViewers, disposeAllSplatViewers } from "./splat_viewer.js?v=0.4.2";
import { initLightbox, openImageLightbox, closeImageLightbox, copyImageLink, handleUnsupportedModify, open3DLightbox, close3DLightbox } from "./lightbox.js?v=0.4.2";

async function withSplatPause(fn) {
    pauseAllSplatViewers();
    try {
        return await fn();
    } finally {
        resumeAllSplatViewers();
    }
}
import { fetchModelsApi, loadModelApi, unloadModelsApi, uploadImageApi, generateImageApi, generate3DApi, generateVideoApi, getVideoTaskApi, generateDirectorSceneApi, getDirectorTaskApi, planDirectorSceneApi, remixVideoApi, storyboardDirectorApi, chainDirectorApi, getChainedTaskApi, streamChatCompletion } from "./api.js";
import {
    chatSessions,
    activeSessionId,
    getActiveSession,
    createNewSession,
    switchSession,
    deleteSession,
    clearAllSessions,
    exportCurrentChat,
    autoTitleSession,
    saveSessionsState,
    loadSessionsState,
    renderSessionsList,
    registerSessionCallbacks
} from "./sessions.js";

// Application State
let activeModel = "";
let activeDraftModel = null;
let activeImageModel = null;
let active3DModel = null;
let activeVideoModel = null;
let cachedModelsList = [];
let attachedReferenceImageUrl = null;

// DOM Elements
const newChatBtn = document.getElementById("new-chat-btn");
const headerNewChatBtn = document.getElementById("header-new-chat-btn");
const exportChatBtn = document.getElementById("export-chat-btn");
const clearSessionsBtn = document.getElementById("clear-sessions-btn");
const modelSelect = document.getElementById("model-select");
const draftSelect = document.getElementById("draft-select");
const customModelGroup = document.getElementById("custom-model-group");
const customModelInput = document.getElementById("custom-model-input");
const customDraftGroup = document.getElementById("custom-draft-group");
const customDraftInput = document.getElementById("custom-draft-input");
const draftTokensSelect = document.getElementById("draft-tokens-select");
const kvSizeInput = document.getElementById("kv-size-input");
const loadModelBtn = document.getElementById("load-model-btn");
const unloadModelBtn = document.getElementById("unload-model-btn");
const tempSlider = document.getElementById("temp-slider");
const tempVal = document.getElementById("temp-val");
const tokensInput = document.getElementById("tokens-input");
const reasoningCheckbox = document.getElementById("reasoning-checkbox");
const reasoningContainer = document.getElementById("reasoning-toggle-container");
const reasoningStateBadge = document.getElementById("reasoning-state-badge");
const statusBadge = document.getElementById("status-badge");
const statusText = document.getElementById("status-text");
const currentModelHeader = document.getElementById("current-model-header");
const headerSpeculationBadge = document.getElementById("header-speculation-badge");
const chatContainer = document.getElementById("chat-container");
const userInput = document.getElementById("user-input");
const directorModeToggle = document.getElementById("director-mode-toggle");
const directorStateBadge = document.getElementById("director-state-badge");
const directorCinematographyGroup = document.getElementById("director-cinematography-group");
const cameraMotionSelect = document.getElementById("camera-motion-select");
const cameraFramingSelect = document.getElementById("camera-framing-select");
const cameraAngleSelect = document.getElementById("camera-angle-select");
const cameraLightingSelect = document.getElementById("camera-lighting-select");
const cameraLensSelect = document.getElementById("camera-lens-select");
const cameraStyleSelect = document.getElementById("camera-style-select");
const cameraAudioMoodSelect = document.getElementById("camera-audio-mood-select");
const directorEnhanceSelect = document.getElementById("director-enhance-select");
const directorPlanBtn = document.getElementById("director-plan-btn");
const directorStoryboardBtn = document.getElementById("director-storyboard-btn");
const videoRemixModeSelect = document.getElementById("video-remix-mode-select");
const inlineRemixModeSelect = document.getElementById("inline-remix-mode-select");

if (videoRemixModeSelect && inlineRemixModeSelect) {
    videoRemixModeSelect.addEventListener("change", () => {
        inlineRemixModeSelect.value = videoRemixModeSelect.value;
    });
    inlineRemixModeSelect.addEventListener("change", () => {
        videoRemixModeSelect.value = inlineRemixModeSelect.value;
    });
}

const pendingDirectorPlans = new Map();
const pendingStoryboards = new Map();

function getDirectorCinematographyPayload() {
    return {
        camera_motion: cameraMotionSelect ? cameraMotionSelect.value : "auto",
        shot_scale: cameraFramingSelect ? cameraFramingSelect.value : "auto",
        camera_angle: cameraAngleSelect ? cameraAngleSelect.value : "auto",
        lighting: cameraLightingSelect ? cameraLightingSelect.value : "auto",
        lens: cameraLensSelect ? cameraLensSelect.value : "35mm_anamorphic",
        speed: "normal",
        visual_style: (cameraStyleSelect && cameraStyleSelect.value) ? cameraStyleSelect.value : null,
        audio_mood: (cameraAudioMoodSelect && cameraAudioMoodSelect.value) ? cameraAudioMoodSelect.value : null,
    };
}

function getDirectorEnhanceMode() {
    return directorEnhanceSelect ? directorEnhanceSelect.value : "auto";
}

export const DEFAULT_INPUT_PLACEHOLDER = "Ask anything";

/**
 * Permanently locks and ensures the input field placeholder is "Ask anything".
 */
export function ensureInputPlaceholder() {
    if (userInput) {
        userInput.placeholder = DEFAULT_INPUT_PLACEHOLDER;
        userInput.setAttribute("placeholder", DEFAULT_INPUT_PLACEHOLDER);
    }
}

// Lock placeholder property on userInput element instance so no external or legacy code can mutate it
if (userInput) {
    ensureInputPlaceholder();
    try {
        Object.defineProperty(userInput, "placeholder", {
            get: () => DEFAULT_INPUT_PLACEHOLDER,
            set: () => {
                userInput.setAttribute("placeholder", DEFAULT_INPUT_PLACEHOLDER);
            },
            configurable: true,
            enumerable: true
        });
    } catch (e) {
        console.debug("Note: DOM placeholder property locking skipped", e);
    }
}
const sendBtn = document.getElementById("send-btn");
const uploadBtn = document.getElementById("upload-btn");
const imageUploadInput = document.getElementById("image-upload-input");
const attachedImageContainer = document.getElementById("attached-image-container");
const attachedImageThumb = document.getElementById("attached-image-thumb");
const attachedImageName = document.getElementById("attached-image-name");
const sidebar = document.getElementById("sidebar");
const sidebarToggleBtn = document.getElementById("sidebar-toggle-btn");
const sidebarCloseBtn = document.getElementById("sidebar-close-btn");
const sidebarBackdrop = document.getElementById("sidebar-backdrop");
const headerStatusDot = document.getElementById("header-status-dot");
const headerStatusLabel = document.getElementById("header-status-label");
const autoExpandToggle = document.getElementById("auto-expand-toggle");
const directorDesc = document.getElementById("director-status-desc");

/**
 * Checks if current viewport is mobile (< 768px).
 * @returns {boolean}
 */
export function isMobileView() {
    return window.innerWidth <= 768;
}

/**
 * Updates UI server status indicators.
 * @param {string} status
 * @param {string} color
 * @param {string} text
 */
export function updateServerStatus(status, color, text) {
    if (statusText) statusText.textContent = text;
    const dot = statusBadge ? statusBadge.querySelector(".status-dot") : null;
    if (dot) dot.style.backgroundColor = color;
    if (headerStatusDot) {
        headerStatusDot.style.backgroundColor = color;
        headerStatusDot.parentElement.title = `Server Status: ${text}`;
    }
    if (headerStatusLabel) {
        headerStatusLabel.textContent = text.replace("Server ", "").replace("Model ", "");
    }
    if (statusBadge) {
        if (color === "#ef4444") {
            statusBadge.style.borderColor = "rgba(239, 68, 68, 0.25)";
            statusBadge.style.color = "#ef4444";
        } else if (color === "#fbbf24") {
            statusBadge.style.borderColor = "rgba(251, 191, 36, 0.25)";
            statusBadge.style.color = "#fbbf24";
        } else {
            statusBadge.style.borderColor = "var(--status-connected-border)";
            statusBadge.style.color = "var(--status-connected)";
        }
    }
}

/**
 * Sidebar navigation handling
 */
export function toggleSidebar() {
    if (isMobileView()) {
        document.body.classList.toggle("sidebar-open");
        document.body.classList.remove("sidebar-collapsed");
    } else {
        const isCollapsed = document.body.classList.toggle("sidebar-collapsed");
        try {
            localStorage.setItem("tpm_mlx_sidebar_collapsed", isCollapsed ? "true" : "false");
        } catch(e) {}
    }
}

export function closeSidebar() {
    if (isMobileView()) {
        document.body.classList.remove("sidebar-open");
    } else {
        document.body.classList.add("sidebar-collapsed");
        try {
            localStorage.setItem("tpm_mlx_sidebar_collapsed", "true");
        } catch(e) {}
    }
}

export function openSidebar() {
    if (isMobileView()) {
        document.body.classList.add("sidebar-open");
    } else {
        document.body.classList.remove("sidebar-collapsed");
        try {
            localStorage.setItem("tpm_mlx_sidebar_collapsed", "false");
        } catch(e) {}
    }
}

/**
 * Checks if a model name refers to a Video generator.
 * @param {string} name
 * @returns {boolean}
 */
export function isVideoModelName(name) {
    if (!name) return false;
    const lower = name.toLowerCase();
    return lower.includes("fastframes") || 
           lower.includes("wan") || 
           lower.includes("phantom") ||
           lower.includes("video") ||
           lower.includes("cogvideo") ||
           lower.includes("ltx");
}

/**
 * Checks if a model name refers to a 3D geometry generator.
 * @param {string} name
 * @returns {boolean}
 */
export function is3DModelName(name) {
    if (!name || isVideoModelName(name)) return false;
    const lower = name.toLowerCase();
    return lower.includes("3d") || 
           lower.includes("hunyuan3d") || 
           lower.includes("hy3d") || 
           lower.includes("flito") ||
           lower.includes("shap-e") || 
           lower.includes("triposr") || 
           lower.includes("point-e");
}

/**
 * Checks if a model name refers to an image diffusion model.
 * @param {string} name
 * @returns {boolean}
 */
export function isImageModelName(name) {
    if (!name || isVideoModelName(name) || is3DModelName(name)) return false;
    const lower = name.toLowerCase();
    return lower.includes("flux") || 
           lower.includes("diffusion") || 
           (lower.includes("bonsai") && lower.includes("image")) || 
           (lower.includes("qwen") && lower.includes("image")) ||
           lower.includes("studio-image") ||
           lower.includes("klein") ||
           lower.includes("sdxl") ||
           lower.includes("stable-diffusion") ||
           lower.includes("z-image") ||
           lower.includes("z_image") ||
           lower.includes("zimage");
}

/**
 * Strips organizational repo prefixes for clean, single-line mobile dropdown display.
 * @param {string} modelId 
 * @param {boolean} isActive 
 * @returns {string}
 */
export function formatModelDisplayLabel(modelId, isActive = false) {
    if (!modelId) return "";
    const parts = modelId.split("/");
    const shortName = parts.length > 1 ? parts.slice(1).join("/") : modelId;
    return shortName + (isActive ? " (active)" : "");
}

/**
 * Updates top header model name and speculation indicator badge.
 */
export function updateHeaderBadge(modelName, draftName, specMode, hasMtp, draftTokens, backend) {
    window._lastSpecMode = specMode;
    window._lastHasMtp = hasMtp;
    window._lastDraftTokens = draftTokens;
    window._lastBackend = backend;

    const isMobile = isMobileView();
    currentModelHeader.textContent = modelName ? (isMobile ? modelName.split("/").pop() : modelName) : "Select and Load a Model";
    currentModelHeader.title = modelName || "";
    
    const isVideo = (backend === 'video') || isVideoModelName(modelName);
    const is3D = !isVideo && ((backend === '3d') || is3DModelName(modelName));
    const isImage = !isVideo && !is3D && ((backend === 'image') || isImageModelName(modelName));

    if (modelName) {
        headerSpeculationBadge.style.display = "inline-block";
        if (isVideo) {
            headerSpeculationBadge.textContent = isMobile ? "🎬 Video Gen" : "🎬 FastFrames-S Video Generator";
            headerSpeculationBadge.title = "Native 2-Step Causal Video Synthesis on MLX";
            headerSpeculationBadge.style.background = "rgba(234, 88, 12, 0.15)";
            headerSpeculationBadge.style.color = "#fb923c";
            headerSpeculationBadge.style.borderColor = "rgba(234, 88, 12, 0.4)";
        } else if (is3D) {
            headerSpeculationBadge.textContent = isMobile ? "🧊 3D Gen" : "🧊 Hunyuan3D Mesh Generator";
            headerSpeculationBadge.title = "Native 3D Geometry Synthesis on MLX";
            headerSpeculationBadge.style.background = "rgba(138, 43, 226, 0.15)";
            headerSpeculationBadge.style.color = "#d8b4fe";
            headerSpeculationBadge.style.borderColor = "rgba(138, 43, 226, 0.4)";
        } else if (isImage) {
            headerSpeculationBadge.textContent = isMobile ? "🎨 Image Gen" : "🎨 Flow Matching Image Generator";
            headerSpeculationBadge.title = "Native Diffusion Flow Matching Image Generator on MLX";
            headerSpeculationBadge.style.background = "var(--card-bg-subtle)";
            headerSpeculationBadge.style.color = "var(--text-primary)";
            headerSpeculationBadge.style.borderColor = "var(--border-hover)";
        } else if (specMode === "mtp" || hasMtp) {
            const tokensText = draftTokens ? `${draftTokens} Draft Tokens` : "Active";
            headerSpeculationBadge.textContent = isMobile ? `⚡ MTP (${draftTokens || 3} tok)` : `⚡ MTP Speculation (${tokensText}) [${(backend || 'LLM').toUpperCase()}]`;
            headerSpeculationBadge.title = `MTP Speculative Decoding with ${draftTokens || 3} tokens lookahead`;
            headerSpeculationBadge.style.background = "var(--status-connected-bg)";
            headerSpeculationBadge.style.color = "var(--status-connected)";
            headerSpeculationBadge.style.borderColor = "var(--status-connected-border)";
        } else if (specMode === "draft" && draftName) {
            headerSpeculationBadge.textContent = isMobile ? "⚡ Draft Spec" : `⚡ Draft Speculation [${(backend || 'LLM').toUpperCase()}]`;
            headerSpeculationBadge.title = `Draft Speculation via ${draftName}`;
            headerSpeculationBadge.style.background = "var(--surface-hover)";
            headerSpeculationBadge.style.color = "var(--text-primary)";
            headerSpeculationBadge.style.borderColor = "var(--border-hover)";
        } else {
            headerSpeculationBadge.textContent = isMobile ? "Standard" : `Standard Decoding [${(backend || 'LLM').toUpperCase()}]`;
            headerSpeculationBadge.title = "Standard autoregressive single-token decoding";
            headerSpeculationBadge.style.background = "var(--card-bg-subtle)";
            headerSpeculationBadge.style.color = "var(--text-secondary)";
            headerSpeculationBadge.style.borderColor = "var(--border-color)";
        }
    } else {
        headerSpeculationBadge.style.display = "none";
    }
}

/**
 * Suggests matching companion draft assistant for base model.
 * @param {string} baseModelId
 */
export function autoSelectMatchingDraft(baseModelId) {
    if (!baseModelId || baseModelId === "__CUSTOM__") return;
    if (isImageModelName(baseModelId)) {
        draftSelect.value = "__NONE__";
        return;
    }
    const lower = baseModelId.toLowerCase();
    const cleanBase = lower.replace(/^.*?\//, "").replace(/-4bit|-8bit|-bf16|-fp16|-it|-instruct/g, "");
    
    // Find matching companion assistant option in draftSelect dynamically
    let matchIdx = -1;
    // Pass 1: exact match with preference for official bf16 assistant on Gemma
    for (let i = 0; i < draftSelect.options.length; i++) {
        const optVal = draftSelect.options[i].value;
        const optLower = optVal.toLowerCase();
        if (optVal === "__AUTO__" || optVal === "__NONE__" || optVal === "__CUSTOM__") continue;

        const cleanDraft = optLower.replace(/^.*?\//, "").replace(/-4bit|-8bit|-bf16|-fp16|-it|-instruct/g, "");
        const draftWithoutTag = cleanDraft.replace(/-mtp|-assistant|_mtp|_assistant/g, "");

        if (draftWithoutTag === cleanBase || cleanDraft.includes(cleanBase)) {
            if (lower.includes("gemma") && optLower.includes("bf16")) {
                matchIdx = i;
                break;
            }
            if (matchIdx === -1) matchIdx = i;
        }

        // Tokenized match: all base tokens present in draft name with mtp/assistant tag
        const baseTokens = cleanBase.split(/[-_]/).filter(t => t.length > 0);
        const draftTokens = optLower.split(/[-_/]/).filter(t => t.length > 0);
        const allBaseTokens = baseTokens.every(tok => draftTokens.includes(tok));
        const hasSpecTag = draftTokens.some(t => t.includes("mtp") || t.includes("assistant"));
        if (allBaseTokens && hasSpecTag) {
            if (lower.includes("gemma") && optLower.includes("bf16")) {
                matchIdx = i;
                break;
            }
            if (matchIdx === -1) matchIdx = i;
        }
    }

    if (matchIdx !== -1) {
        draftSelect.selectedIndex = matchIdx;
    } else {
        // Reset to None (Single-Token Baseline) when model has no companion assistant
        draftSelect.value = "__NONE__";
    }
}

/**
 * Adjusts visible controls when an image model vs text LLM is selected.
 */
export function handleModelSelectionChange() {
    let selectedVal = modelSelect.value;
    if (selectedVal === "__CUSTOM__") {
        selectedVal = customModelInput.value.trim();
    }
    const isVideo = isVideoModelName(selectedVal);
    const is3D = !isVideo && is3DModelName(selectedVal);
    const isImage = !isVideo && !is3D && isImageModelName(selectedVal);
    
    const noticeEl = document.getElementById("image-model-notice");
    const tempContainer = tempSlider.closest(".control-group");
    const tokensContainer = tokensInput.closest(".control-group");
    const kvContainer = kvSizeInput.closest(".control-group");
    const lookaheadContainer = draftTokensSelect.closest(".control-group");
    const draftContainer = draftSelect.closest(".control-group");
    const paramsTitle = document.getElementById("parameters-section-title");
    const resContainer = document.getElementById("image-resolution-container");
    const stepsContainer = document.getElementById("image-steps-container");
    const stepsSlider = document.getElementById("image-steps-slider");
    const stepsVal = document.getElementById("image-steps-val");
    const dirContainer = document.getElementById("image-director-container");
    const threedQualityContainer = document.getElementById("threed-quality-container");
    const threedQualitySelect = document.getElementById("threed-quality-select");
    const threedPaintResContainer = document.getElementById("threed-paint-res-container");
    const threedTexResContainer = document.getElementById("threed-texture-res-container");
    const videoDurationContainer = document.getElementById("video-duration-container");
    const videoDirectorContainer = document.getElementById("video-director-container");
    const directorCinematographyGroup = document.getElementById("director-cinematography-group");
    const reasoningParent = reasoningContainer ? reasoningContainer.closest(".control-group") : null;

    if (isVideo) {
        // Hide MTP & text-generation controls
        if (draftContainer) draftContainer.style.display = "none";
        if (customDraftGroup) customDraftGroup.style.display = "none";
        if (lookaheadContainer) lookaheadContainer.style.display = "none";
        if (kvContainer) kvContainer.style.display = "none";
        if (paramsTitle) paramsTitle.style.display = "none";
        if (tempContainer) tempContainer.style.display = "none";
        if (tokensContainer) tokensContainer.style.display = "none";
        if (reasoningParent) reasoningParent.style.display = "none";

        draftSelect.value = "__NONE__";
        draftSelect.disabled = true;
        draftTokensSelect.disabled = true;
        kvSizeInput.disabled = true;
        tempSlider.disabled = true;
        tokensInput.disabled = true;
        reasoningCheckbox.disabled = true;

        const lowerSel = (selectedVal || "").toLowerCase();
        if (noticeEl) {
            if (lowerSel.includes("ltx")) {
                noticeEl.innerHTML = '🎬 <b>LTX-2.5 / 2.3 Distilled Q4 (MLX)</b>: Native 24fps video + synchronized audio (up to 1080p & 10s causal extend). Attach an image to remix.';
            } else if (lowerSel.includes("phantom")) {
                noticeEl.innerHTML = '🎬 <b>Phantom-Wan 1.3B (MLX 4-bit)</b>: Multi-subject Image-to-Video & Subject-to-Video. Reference-injected chained CFG.';
            } else if (lowerSel.includes("wan")) {
                noticeEl.innerHTML = '🎥 <b>Wan2.2 / Wan2.1 (MLX)</b>: FlowUniPC video diffusion. Attach an image to animate or remix.';
            } else {
                noticeEl.innerHTML = '⚡ <b>FastFrames-S (MLX)</b>: Autoregressive 2-step causal video generation at 832×480 (16 fps). Constant unified memory.';
            }
            noticeEl.style.display = "block";
        }
        if (resContainer) resContainer.style.display = "none";
        if (stepsContainer) stepsContainer.style.display = "none";
        if (dirContainer) dirContainer.style.display = "none";
        if (threedQualityContainer) threedQualityContainer.style.display = "none";
        if (threedPaintResContainer) threedPaintResContainer.style.display = "none";
        if (threedTexResContainer) threedTexResContainer.style.display = "none";
        if (videoDurationContainer) videoDurationContainer.style.display = "block";
        if (videoDirectorContainer) videoDirectorContainer.style.display = "block";
    } else if (is3D) {
        if (videoDurationContainer) videoDurationContainer.style.display = "none";
        if (videoDirectorContainer) videoDirectorContainer.style.display = "none";
        if (directorCinematographyGroup) directorCinematographyGroup.style.display = "none";
        // Hide MTP & text-generation controls
        if (draftContainer) draftContainer.style.display = "none";
        if (customDraftGroup) customDraftGroup.style.display = "none";
        if (lookaheadContainer) lookaheadContainer.style.display = "none";
        if (kvContainer) kvContainer.style.display = "none";
        if (paramsTitle) paramsTitle.style.display = "none";
        if (tempContainer) tempContainer.style.display = "none";
        if (tokensContainer) tokensContainer.style.display = "none";
        if (reasoningParent) reasoningParent.style.display = "none";

        draftSelect.value = "__NONE__";
        draftSelect.disabled = true;
        draftTokensSelect.disabled = true;
        kvSizeInput.disabled = true;
        tempSlider.disabled = true;
        tokensInput.disabled = true;
        reasoningCheckbox.disabled = true;

        if (noticeEl) {
            noticeEl.innerHTML = '🧊 <b>Hunyuan3D-2.1 (MLX)</b>: Synthesizes watertight 3D polygon meshes (.glb) directly from prompts or reference images.';
            noticeEl.style.display = "block";
        }
        if (resContainer) resContainer.style.display = "none";
        if (stepsContainer) stepsContainer.style.display = "none";
        if (dirContainer) dirContainer.style.display = "none";
        if (threedQualityContainer) threedQualityContainer.style.display = "block";
        const isPbrMode = threedQualitySelect && threedQualitySelect.value === "pbr";
        if (threedPaintResContainer) threedPaintResContainer.style.display = isPbrMode ? "block" : "none";
        if (threedTexResContainer) threedTexResContainer.style.display = "block";

        if (threedQualitySelect && !threedQualitySelect.dataset.listenerBound) {
            threedQualitySelect.dataset.listenerBound = "true";
            threedQualitySelect.addEventListener("change", () => {
                const isPbrNow = threedQualitySelect.value === "pbr";
                if (threedPaintResContainer) {
                    threedPaintResContainer.style.display = isPbrNow ? "block" : "none";
                }
            });
        }
    } else if (isImage) {
        // Hide MTP & text-generation controls completely (never show MTP for image models)
        if (draftContainer) draftContainer.style.display = "none";
        if (customDraftGroup) customDraftGroup.style.display = "none";
        if (lookaheadContainer) lookaheadContainer.style.display = "none";
        if (kvContainer) kvContainer.style.display = "none";
        if (paramsTitle) paramsTitle.style.display = "none";
        if (tempContainer) tempContainer.style.display = "none";
        if (tokensContainer) tokensContainer.style.display = "none";
        if (reasoningParent) reasoningParent.style.display = "none";

        draftSelect.value = "__NONE__";
        draftSelect.disabled = true;
        draftTokensSelect.disabled = true;
        kvSizeInput.disabled = true;
        tempSlider.disabled = true;
        tokensInput.disabled = true;
        reasoningCheckbox.disabled = true;

        if (noticeEl) {
            noticeEl.innerHTML = '⚡ <b>Diffusion Mode</b>: Text LLM & KV caches unloaded. Dedicated to image generation.';
            noticeEl.style.display = "block";
        }
        if (resContainer) resContainer.style.display = "flex";
        if (stepsContainer) stepsContainer.style.display = "flex";
        if (dirContainer) dirContainer.style.display = "block";
        if (threedQualityContainer) threedQualityContainer.style.display = "none";
        if (threedPaintResContainer) threedPaintResContainer.style.display = "none";
        if (threedTexResContainer) threedTexResContainer.style.display = "none";
        if (videoDurationContainer) videoDurationContainer.style.display = "none";
        if (videoDirectorContainer) videoDirectorContainer.style.display = "none";
        if (directorCinematographyGroup) directorCinematographyGroup.style.display = "none";

        // Auto-adjust default step count based on model family (8 for Qwen Turbo, 40 for Qwen Base, 4 for FLUX/Z-Image)
        if (stepsSlider && stepsVal) {
            const lowerSel = (selectedVal || "").toLowerCase();
            let recSteps = 4;
            if ((lowerSel.includes("qwen") && lowerSel.includes("image")) || lowerSel.includes("studio-image")) {
                recSteps = lowerSel.includes("turbo") ? 8 : 40;
            }
            stepsSlider.value = String(recSteps);
            stepsVal.textContent = String(recSteps);
        }
    } else {
        // Restore MTP & LLM controls
        if (draftContainer) {
            draftContainer.style.display = "flex";
            draftContainer.style.opacity = "1";
            draftContainer.style.filter = "none";
            draftContainer.style.pointerEvents = "auto";
        }
        if (customDraftGroup) {
            customDraftGroup.style.display = draftSelect.value === "__CUSTOM__" ? "flex" : "none";
        }
        if (lookaheadContainer) {
            lookaheadContainer.style.display = "flex";
            lookaheadContainer.style.opacity = "1";
            lookaheadContainer.style.filter = "none";
            lookaheadContainer.style.pointerEvents = "auto";
        }
        if (kvContainer) {
            kvContainer.style.display = "flex";
            kvContainer.style.opacity = "1";
            kvContainer.style.filter = "none";
            kvContainer.style.pointerEvents = "auto";
        }
        if (paramsTitle) {
            paramsTitle.style.display = "block";
            paramsTitle.style.opacity = "1";
        }
        if (tempContainer) {
            tempContainer.style.display = "flex";
            tempContainer.style.opacity = "1";
            tempContainer.style.filter = "none";
            tempContainer.style.pointerEvents = "auto";
        }
        if (tokensContainer) {
            tokensContainer.style.display = "flex";
            tokensContainer.style.opacity = "1";
            tokensContainer.style.filter = "none";
            tokensContainer.style.pointerEvents = "auto";
        }
        if (reasoningParent) {
            reasoningParent.style.display = "flex";
            reasoningParent.style.opacity = "1";
            reasoningParent.style.filter = "none";
            reasoningParent.style.pointerEvents = "auto";
        }

        draftSelect.disabled = false;
        draftTokensSelect.disabled = false;
        kvSizeInput.disabled = false;
        tempSlider.disabled = false;
        tokensInput.disabled = false;
        reasoningCheckbox.disabled = false;

        if (noticeEl) noticeEl.style.display = "none";
        if (resContainer) resContainer.style.display = "none";
        if (stepsContainer) stepsContainer.style.display = "none";
        if (dirContainer) dirContainer.style.display = "none";
        if (threedQualityContainer) threedQualityContainer.style.display = "none";
        if (threedPaintResContainer) threedPaintResContainer.style.display = "none";
        if (threedTexResContainer) threedTexResContainer.style.display = "none";
        if (videoDurationContainer) videoDurationContainer.style.display = "none";
        if (videoDirectorContainer) videoDirectorContainer.style.display = "none";
        if (directorCinematographyGroup) directorCinematographyGroup.style.display = "none";
        autoSelectMatchingDraft(selectedVal);
    }
}

/**
 * Extracts resolution like 1024x1024, 16:9, 1:1 from user prompt.
 * @param {string} text
 * @param {string} fallback
 * @returns {string}
 */
export function extractResolution(text, fallback = "1024x1024") {
    if (!text) return fallback;
    const lower = text.toLowerCase();
    
    const dimMatch = lower.match(/\b(\d{3,4})\s*[xX×*]\s*(\d{3,4})\b/);
    if (dimMatch) {
        return `${dimMatch[1]}x${dimMatch[2]}`;
    }
    
    if (/\b16\s*:\s*9\b/.test(lower)) return "1024x576";
    if (/\b9\s*:\s*16\b/.test(lower)) return "576x1024";
    if (/\b4\s*:\s*3\b/.test(lower)) return "1024x768";
    if (/\b3\s*:\s*4\b/.test(lower)) return "768x1024";
    if (/\b1\s*:\s*1\b/.test(lower) || /\b(square|1k)\b/.test(lower)) return "1024x1024";

    return fallback;
}

/**
 * Synchronizes the reasoning state badge text and style.
 */
export function updateReasoningBadge() {
    if (!reasoningStateBadge) return;
    if (reasoningCheckbox.checked) {
        reasoningStateBadge.textContent = "ON";
        reasoningStateBadge.style.background = "var(--surface-hover)";
        reasoningStateBadge.style.color = "var(--text-primary)";
        reasoningStateBadge.style.borderColor = "var(--border-hover)";
    } else {
        reasoningStateBadge.textContent = "OFF";
        reasoningStateBadge.style.background = "var(--card-bg-subtle)";
        reasoningStateBadge.style.color = "var(--text-tertiary)";
        reasoningStateBadge.style.borderColor = "var(--border-color)";
    }
}

/**
 * Attaches a reference image for image-to-image editing or VLM vision understanding.
 * @param {string} url
 * @param {string} displayName
 */
export function attachReferenceImage(url, displayName = "Reference Image", options = {}) {
    const modelLower = (activeModel || "").toLowerCase();
    const isEditImageModel = modelLower.includes("flux") || (modelLower.includes("qwen") && modelLower.includes("image")) || modelLower.includes("studio-image");
    const isVlm = !isImageModelName(activeModel) && (modelLower.includes("gemma") || modelLower.includes("qwen") || modelLower.includes("vl"));
    const isVideo = isVideoModelName(activeModel) || Boolean(options && options.allowVideoRemix);

    if (!isEditImageModel && !isVlm && !isVideo) {
        handleUnsupportedModify();
        return;
    }

    attachedReferenceImageUrl = url;
    attachedImageThumb.src = url;
    attachedImageName.textContent = displayName;
    attachedImageContainer.style.display = "inline-flex";
    if (inlineRemixModeSelect) {
        if (isVideo) {
            if (videoRemixModeSelect) inlineRemixModeSelect.value = videoRemixModeSelect.value;
            inlineRemixModeSelect.style.display = "inline-block";
        } else {
            inlineRemixModeSelect.style.display = "none";
        }
    }
    ensureInputPlaceholder();
    userInput.focus();
}

/**
 * Removes reference image.
 */
export function clearAttachedReferenceImage() {
    attachedReferenceImageUrl = null;
    attachedImageContainer.style.display = "none";
    attachedImageThumb.src = "";
    if (inlineRemixModeSelect) inlineRemixModeSelect.style.display = "none";
    ensureInputPlaceholder();
}

/**
 * Builds HTML for a generated image card.
 */
export function buildImageCardHtml(item) {
    const promptSafe = escapeHtml(item.imagePrompt || "");
    const revisedSafe = escapeHtml(item.revisedPrompt || "");
    const altText = revisedSafe || promptSafe || "Generated Image";
    const supportsEdit = item.supportsEdit !== undefined ? item.supportsEdit : true;

    return `
        <div class="image-result-card">
            <img src="${item.url}" class="generated-image" alt="${altText}" title="Click to view full screen" />
            ${revisedSafe && revisedSafe !== promptSafe ? `
                <div class="revised-prompt-tag">
                    <b>🪄 Visual Prompt:</b> ${revisedSafe}
                </div>
            ` : ''}
            <div class="image-actions">
                <button type="button" class="img-action-btn" onclick="openImageLightbox('${item.url}', this.closest('.image-result-card').querySelector('.generated-image').alt)">
                    🔍 Expand
                </button>
                <a href="${item.url}" download="generated_image.png" class="img-action-btn">
                    ⬇️ Download PNG
                </a>
                ${supportsEdit ? `
                    <button type="button" class="img-action-btn" onclick="attachReferenceImage('${item.url}', 'Generated Image')">
                        ✏️ Modify Image
                    </button>
                ` : `
                    <button type="button" class="img-action-btn" style="opacity: 0.55;" title="Image-to-Image editing is supported by Qwen-Image-2.1 and FLUX.2 Klein models" onclick="handleUnsupportedModify()">
                        ✏️ Modify (Qwen / FLUX only)
                    </button>
                `}
                <button type="button" class="img-action-btn" onclick="copyImageLink(this, '${item.url}')">
                    📋 Copy Link
                </button>
                <button type="button" class="img-action-btn" onclick="remixImageToVideo('${item.url}')" style="background: rgba(0, 180, 216, 0.15); border-color: rgba(0, 180, 216, 0.4); color: #7dd3fc;" title="Remix or animate this image into a video">
                    🎬 Remix to Video
                </button>
                <button type="button" class="img-action-btn" onclick="convertTo3D('${item.url}')" style="background: rgba(138, 43, 226, 0.15); border-color: rgba(138, 43, 226, 0.4); color: #d8b4fe;" title="Convert 2D image into watertight 3D geometry">
                    🧊 Convert to 3D
                </button>
            </div>
        </div>
    `;
}

/**
 * Builds HTML for a generated 3D mesh card.
 */
export function build3DCardHtml(item, metrics = {}) {
    const glbUrl = item.glb_url || "";
    const usdzUrl = item.usdz_url || "";
    const plyUrl = item.ply_url || "";
    const spzUrl = item.spz_url || "";
    const splatUrl = spzUrl || plyUrl;
    const hasSplat = Boolean(splatUrl);
    const cardId = `card3d_${Math.random().toString(36).slice(2, 9)}`;

    if (hasSplat) {
        setTimeout(() => {
            const el = document.getElementById(`splat-${cardId}`);
            if (el) mountSplatViewer(el, splatUrl, { autoRotate: false });
        }, 0);
    }

    return `
        <div class="model-3d-result-card" id="${cardId}">
            ${hasSplat && glbUrl ? `
            <div style="display:flex;gap:6px;padding:8px 12px;border-bottom:1px solid var(--border);background:var(--card-bg-subtle);">
                <button type="button" class="img-action-btn" id="tab-splat-${cardId}" onclick="switch3DCardView('${cardId}','splat','${splatUrl}')" style="background:rgba(0,180,216,0.18);border-color:rgba(0,180,216,0.5);color:#7dd3fc;">
                    ✨ 3D Gaussians
                </button>
                <button type="button" class="img-action-btn" id="tab-glb-${cardId}" onclick="switch3DCardView('${cardId}','glb','${glbUrl}')">
                    🧊 3D Mesh (GLB)
                </button>
            </div>` : ''}
            <div class="model-3d-canvas-wrapper">
                ${hasSplat ? `<div id="splat-${cardId}" style="width:100%;height:320px;border-radius:10px;overflow:hidden;background:radial-gradient(circle at 50% 50%, rgba(35,42,54,0.9), rgba(12,14,18,0.98));"></div>` : ''}
                ${glbUrl ? `<model-viewer id="mv-${cardId}" src="${glbUrl}" ${usdzUrl ? `ios-src="${usdzUrl}"` : ''} alt="3D Geometry" camera-controls shadow-intensity="1.2" shadow-softness="0.8" tone-mapping="neutral" environment-image="neutral" exposure="1.0" style="${hasSplat ? 'display:none;' : ''}"></model-viewer>` : ''}
            </div>
            <div class="image-actions" style="flex-wrap:wrap;">
                <button type="button" class="img-action-btn" onclick="open3DLightbox('${hasSplat ? splatUrl : glbUrl}', '${hasSplat ? '✨ FLiTo 3D Gaussians' : '🧊 Watertight 3D Geometry'}', '${hasSplat ? 'splat' : 'glb'}')">
                    🔍 Fullscreen 3D
                </button>
                ${glbUrl ? `<a href="${glbUrl}" download="mesh.glb" class="img-action-btn">⬇️ GLB</a>` : ''}
                ${spzUrl ? `<a href="${spzUrl}" download="splat.spz" class="img-action-btn">⬇️ SPZ</a>` : ''}
                ${plyUrl ? `<a href="${plyUrl}" download="splat.ply" class="img-action-btn">⬇️ PLY</a>` : ''}
                ${usdzUrl ? `<a href="${usdzUrl}" download="mesh.usdz" class="img-action-btn">📱 AR QuickLook</a>` : ''}
            </div>
        </div>
    `;
}

window.switch3DCardView = function(cardId, mode, url) {
    const splatEl = document.getElementById(`splat-${cardId}`);
    const mvEl = document.getElementById(`mv-${cardId}`);
    const tabSplat = document.getElementById(`tab-splat-${cardId}`);
    const tabGlb = document.getElementById(`tab-glb-${cardId}`);
    if (mode === "splat" && splatEl) {
        if (mvEl) mvEl.style.display = "none";
        splatEl.style.display = "block";
        mountSplatViewer(splatEl, url, { autoRotate: false });
        if (tabSplat) { tabSplat.style.background = "rgba(0,180,216,0.18)"; tabSplat.style.color = "#7dd3fc"; }
        if (tabGlb) { tabGlb.style.background = ""; tabGlb.style.color = ""; }
    } else if (mvEl) {
        if (splatEl) { disposeSplatViewer(splatEl); splatEl.style.display = "none"; }
        mvEl.style.display = "block";
        if (tabGlb) { tabGlb.style.background = "rgba(0,180,216,0.18)"; tabGlb.style.color = "#7dd3fc"; }
        if (tabSplat) { tabSplat.style.background = ""; tabSplat.style.color = ""; }
    }
};

/**
 * Builds HTML for 3D generation telemetry bar.
 */
export function build3DMetricsHtml(metrics = {}) {
    const isFlito = (metrics.backend || "").toLowerCase().includes("flito");
    const modelLabel = isFlito ? "FLiTo 1-Step (MLX)" : "Hunyuan3D 2.1 (MLX)";
    return `
        <div class="metric" data-tooltip="Model used for 3D Geometry generation">
            <span class="metric-icon">${isFlito ? '✨' : '🧊'}</span>
            <span class="metric-val" style="color: var(--primary);">${modelLabel}</span>
        </div>
        ${metrics.generation_time_s !== undefined ? `
        <div class="metric" data-tooltip="Total 3D Generation Latency">
            <span class="metric-icon">⏱️</span>
            <span>Latency:</span>
            <span class="metric-val">${metrics.generation_time_s}s</span>
        </div>` : ''}
        ${metrics.gaussian_count ? `
        <div class="metric" data-tooltip="3D Gaussian Splat Count">
            <span class="metric-icon">✨</span>
            <span>Gaussians:</span>
            <span class="metric-val">${metrics.gaussian_count.toLocaleString()}</span>
        </div>` : ''}
        ${metrics.faces ? `
        <div class="metric" data-tooltip="Polygon Face Count">
            <span class="metric-icon">🔺</span>
            <span>Faces:</span>
            <span class="metric-val">${metrics.faces.toLocaleString()}</span>
        </div>` : ''}
        ${metrics.vertices ? `
        <div class="metric" data-tooltip="Polygon Vertex Count">
            <span class="metric-icon">📍</span>
            <span>Vertices:</span>
            <span class="metric-val">${metrics.vertices.toLocaleString()}</span>
        </div>` : ''}
        ${metrics.peak_memory_gb !== undefined ? `
        <div class="metric" data-tooltip="Peak Unified Memory Footprint">
            <span class="metric-icon">💾</span>
            <span>Peak VRAM:</span>
            <span class="metric-val">${metrics.peak_memory_gb} GB</span>
        </div>` : ''}
    `;
}

/**
 * Builds HTML for video generation result card.
 */
export function buildVideoCardHtml(item, metrics = {}) {
    const videoUrl = item.video_url || "";
    return `
        <div class="video-result-card" style="margin-top: 10px; max-width: 520px; border-radius: 14px; overflow: hidden; background: var(--surface); border: 1px solid var(--border);">
            <div class="video-player-wrapper" style="position: relative; width: 100%; aspect-ratio: 832/480; background: #000;">
                <video src="${videoUrl}" controls autoplay loop muted playsinline style="width: 100%; height: 100%; object-fit: contain;"></video>
            </div>
            <div class="image-actions" style="display: flex; gap: 8px; padding: 10px 12px; background: var(--surface-hover);">
                <a href="${videoUrl}" target="_blank" class="img-action-btn">
                    🎬 Popout Video
                </a>
                <a href="${videoUrl}" download="generated_video.mp4" class="img-action-btn">
                    ⬇️ Download MP4
                </a>
            </div>
        </div>
    `;
}

/**
 * Builds HTML for AI Video Director result card (Anchor Keyframe + Animated Video).
 */
export function buildDirectorCardHtml(treatment = {}, anchorUrl = "", videoItem = {}, metrics = {}) {
    const videoUrl = videoItem.video_url || "";
    const badges = [];
    if (treatment.vision_grounded) {
        badges.push('<span style="font-size: 10px; padding: 2px 7px; border-radius: 12px; background: rgba(16, 185, 129, 0.16); color: #34d399; font-weight: 600;">👁️ Vision Grounded</span>');
    }
    if (treatment.enhanced_by_llm) {
        badges.push('<span style="font-size: 10px; padding: 2px 7px; border-radius: 12px; background: rgba(139, 92, 246, 0.18); color: #c4b5fd; font-weight: 600;">🧠 LLM Directed</span>');
    }
    if (!badges.length) {
        badges.push('<span style="font-size: 10.5px; padding: 2px 8px; border-radius: 12px; background: rgba(0, 180, 216, 0.15); color: #00b4d8; font-weight: 600;">AI Director</span>');
    }
    const motionScriptHtml = treatment.motion_prompt ? `
        <details style="margin-top: 6px; font-size: 11.5px;">
            <summary style="cursor: pointer; color: var(--primary); font-weight: 600;">View Director Motion Script</summary>
            <div style="margin-top: 4px; padding: 8px; border-radius: 6px; background: var(--bg-main); color: var(--text-secondary); white-space: pre-wrap;">${escapeHtml(treatment.motion_prompt)}</div>
        </details>` : "";
    return `
        <div class="director-result-card" style="margin-top: 10px; max-width: 580px; border-radius: 14px; overflow: hidden; background: var(--surface); border: 1px solid var(--border);">
            <div style="padding: 10px 14px; background: var(--card-bg-subtle); border-bottom: 1px solid var(--border); display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;">
                <div style="font-weight: 600; font-size: 13px; color: var(--text-primary); display: flex; align-items: center; gap: 6px;">
                    <span>🎬</span><span>AI Video Director & Cinematographer</span>
                </div>
                <div style="display: flex; gap: 6px; align-items: center;">${badges.join("")}</div>
            </div>
            <div style="padding: 10px 14px; font-size: 12px; color: var(--text-secondary); line-height: 1.5; border-bottom: 1px solid var(--border);">
                <div style="margin-bottom: 4px;"><b style="color: var(--text-primary);">Concept:</b> ${escapeHtml(treatment.scene_concept || "Cinematic scene")}</div>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 4px 12px; margin-top: 6px; font-size: 11.5px;">
                    <div><b style="color: var(--text-primary);">Camera:</b> ${escapeHtml(treatment.camera_trajectory || "Dynamic")}</div>
                    <div><b style="color: var(--text-primary);">Optics:</b> ${escapeHtml(treatment.optical_framing || "35mm")}</div>
                    <div><b style="color: var(--text-primary);">Lighting:</b> ${escapeHtml(treatment.lighting_setup || "Natural")}</div>
                    <div><b style="color: var(--text-primary);">Soundscape:</b> ${escapeHtml(treatment.soundscape || "Auto / Native Audio")}</div>
                </div>
                ${motionScriptHtml}
            </div>
            <div style="display: flex; gap: 10px; padding: 12px 14px; background: var(--surface);">
                ${anchorUrl ? `
                <div style="flex: 1; min-width: 0;">
                    <div style="font-size: 11px; font-weight: 600; margin-bottom: 4px; color: var(--text-secondary);">Anchor / Source Frame</div>
                    <div style="aspect-ratio: 832/480; border-radius: 8px; overflow: hidden; border: 1px solid var(--border); background: #000;">
                        <img src="${anchorUrl}" alt="Anchor Keyframe" style="width: 100%; height: 100%; object-fit: cover; cursor: pointer;" onclick="window.open('${anchorUrl}', '_blank')" />
                    </div>
                </div>` : ''}
                <div style="flex: ${anchorUrl ? '1.5' : '1'}; min-width: 0;">
                    <div style="font-size: 11px; font-weight: 600; margin-bottom: 4px; color: var(--text-secondary);">Stage 2: Kinematic Video</div>
                    <div style="aspect-ratio: 832/480; border-radius: 8px; overflow: hidden; border: 1px solid var(--border); background: #000;">
                        <video src="${videoUrl}" controls autoplay loop muted playsinline style="width: 100%; height: 100%; object-fit: contain;"></video>
                    </div>
                </div>
            </div>
            <div class="image-actions" style="display: flex; justify-content: flex-end; gap: 8px; padding: 8px 12px; background: var(--surface-hover);">
                ${anchorUrl ? `<a href="${anchorUrl}" target="_blank" class="img-action-btn">🖼 Keyframe</a>` : ''}
                <a href="${videoUrl}" target="_blank" class="img-action-btn">🎬 Popout Video</a>
                <a href="${videoUrl}" download="cinematic_scene.mp4" class="img-action-btn">⬇️ Download MP4</a>
            </div>
        </div>
    `;
}

export function buildDirectorPlanPreviewHtml(planId, treatment = {}, context = {}) {
    const badges = [];
    if (treatment.vision_grounded) {
        badges.push('<span style="font-size: 10px; padding: 2px 7px; border-radius: 12px; background: rgba(16, 185, 129, 0.16); color: #34d399; font-weight: 600;">👁️ Vision Grounded</span>');
    }
    if (treatment.enhanced_by_llm) {
        badges.push('<span style="font-size: 10px; padding: 2px 7px; border-radius: 12px; background: rgba(139, 92, 246, 0.18); color: #c4b5fd; font-weight: 600;">🧠 LLM Directed</span>');
    } else {
        badges.push('<span style="font-size: 10px; padding: 2px 7px; border-radius: 12px; background: rgba(0, 180, 216, 0.15); color: #00b4d8; font-weight: 600;">Cinematographer Prose</span>');
    }
    return `
        <div class="director-plan-card" style="margin-top: 8px; max-width: 600px; border-radius: 14px; overflow: hidden; background: var(--surface); border: 1px solid var(--border);">
            <div style="padding: 10px 14px; background: var(--card-bg-subtle); border-bottom: 1px solid var(--border); display: flex; align-items: center; justify-content: space-between; gap: 8px;">
                <div style="font-weight: 600; font-size: 13px; color: var(--text-primary);">📝 Director Treatment Preview (Editable)</div>
                <div style="display: flex; gap: 6px;">${badges.join("")}</div>
            </div>
            <div style="padding: 12px 14px; font-size: 12px; color: var(--text-secondary);">
                <div style="margin-bottom: 8px;"><b style="color: var(--text-primary);">Concept:</b> ${escapeHtml(treatment.scene_concept || "")}</div>
                <label style="display: block; font-size: 11px; font-weight: 600; color: var(--text-primary); margin-bottom: 4px;">Motion & Audio Prompt (sent to ${escapeHtml(context.video_model || "video model")})</label>
                <textarea id="plan-motion-${planId}" rows="5" style="width: 100%; box-sizing: border-box; font-size: 12px; padding: 8px; border-radius: 8px; border: 1px solid var(--border); background: var(--bg-main); color: var(--text-primary); resize: vertical;">${escapeHtml(treatment.motion_prompt || "")}</textarea>
                ${!context.skip_anchor && !context.anchor_image_url ? `
                <label style="display: block; font-size: 11px; font-weight: 600; color: var(--text-primary); margin: 8px 0 4px;">Stage 1 Anchor Keyframe Prompt</label>
                <textarea id="plan-anchor-${planId}" rows="3" style="width: 100%; box-sizing: border-box; font-size: 12px; padding: 8px; border-radius: 8px; border: 1px solid var(--border); background: var(--bg-main); color: var(--text-primary); resize: vertical;">${escapeHtml(treatment.anchor_prompt || "")}</textarea>` : ""}
                <div style="display: flex; justify-content: flex-end; gap: 8px; margin-top: 10px;">
                    <button type="button" class="img-action-btn" onclick="renderPlannedTreatment('${planId}')" style="background: rgba(0, 180, 216, 0.18); border-color: rgba(0, 180, 216, 0.5); color: #7dd3fc; font-weight: 600;">🎬 Render This Treatment</button>
                </div>
            </div>
        </div>
    `;
}

export function buildStoryboardPreviewHtml(sbId, sb = {}) {
    const badge = sb.enhanced_by_llm
        ? '<span style="font-size: 10px; padding: 2px 7px; border-radius: 12px; background: rgba(139, 92, 246, 0.18); color: #c4b5fd; font-weight: 600;">🧠 LLM Storyboard</span>'
        : '<span style="font-size: 10px; padding: 2px 7px; border-radius: 12px; background: rgba(0, 180, 216, 0.15); color: #00b4d8; font-weight: 600;">Cinematic 3-Act Arc</span>';
    const shotsHtml = (sb.shots || []).map((s, idx) => `
        <div style="padding: 8px; margin-bottom: 8px; border-radius: 8px; border: 1px solid var(--border); background: var(--bg-main);">
            <div style="font-size: 11px; font-weight: 600; color: var(--text-primary); margin-bottom: 4px;">
                Shot ${idx + 1} · ${escapeHtml(s.shot_scale || "medium_shot")} · ${escapeHtml(s.camera_angle || "eye_level")} · ${escapeHtml(s.camera_motion || "static")} · ${s.duration_s || 5}s
            </div>
            <textarea id="sb-shot-${sbId}-${idx}" rows="3" style="width: 100%; box-sizing: border-box; font-size: 12px; padding: 6px 8px; border-radius: 6px; border: 1px solid var(--border); background: var(--surface); color: var(--text-primary); resize: vertical;">${escapeHtml(s.prompt || "")}</textarea>
        </div>
    `).join("");
    return `
        <div class="director-storyboard-card" style="margin-top: 8px; max-width: 620px; border-radius: 14px; overflow: hidden; background: var(--surface); border: 1px solid var(--border);">
            <div style="padding: 10px 14px; background: var(--card-bg-subtle); border-bottom: 1px solid var(--border); display: flex; align-items: center; justify-content: space-between; gap: 8px;">
                <div style="font-weight: 600; font-size: 13px; color: var(--text-primary);">🎞️ Multi-Shot Storyboard (${(sb.shots || []).length} shots · ~${sb.total_duration_s || 15}s)</div>
                ${badge}
            </div>
            <div style="padding: 12px 14px; font-size: 12px; color: var(--text-secondary);">
                <div style="margin-bottom: 8px;"><b style="color: var(--text-primary);">Concept:</b> ${escapeHtml(sb.narrative_concept || "")}</div>
                ${shotsHtml}
                <div style="display: flex; justify-content: flex-end; gap: 8px; margin-top: 6px;">
                    <button type="button" class="img-action-btn" onclick="renderPlannedStoryboard('${sbId}')" style="background: rgba(0, 180, 216, 0.18); border-color: rgba(0, 180, 216, 0.5); color: #7dd3fc; font-weight: 600;">🎬 Render Chained Sequence</button>
                </div>
            </div>
        </div>
    `;
}

function formatVideoModelLabel(rawModel) {
    const m = (rawModel || "").toLowerCase();
    if (!m) return "Video (MLX)";
    if (m.includes("ltx-2.5") || m.includes("ltx2.5")) return "LTX-2.5 (MLX)";
    if (m.includes("ltx-2.3") || m.includes("ltx2.3")) return "LTX-2.3 (MLX)";
    if (m.includes("ltx")) return "LTX-2 (MLX)";
    if (m.includes("wan2.2") || m.includes("wan22")) return "Wan2.2 (MLX)";
    if (m.includes("wan")) return "Wan (MLX)";
    if (m.includes("fastframes")) return "FastFrames-S (MLX)";
    const base = String(rawModel).split("/").pop();
    return `${base} (MLX)`;
}

/**
 * Builds HTML for video generation telemetry bar.
 */
export function buildVideoMetricsHtml(metrics = {}, modelName = null) {
    const modelLabel = formatVideoModelLabel(metrics.model || modelName);
    return `
        <div class="metric" data-tooltip="Model used for Video generation">
            <span class="metric-icon">🎬</span>
            <span class="metric-val" style="color: var(--primary);">${escapeHtml(modelLabel)}</span>
        </div>
        ${metrics.generation_time_s !== undefined ? `
        <div class="metric" data-tooltip="Total Video Generation Latency">
            <span class="metric-icon">⏱️</span>
            <span>Latency:</span>
            <span class="metric-val">${metrics.generation_time_s}s</span>
        </div>` : ''}
        ${metrics.fps_generated !== undefined ? `
        <div class="metric" data-tooltip="Frames Generated Per Second">
            <span class="metric-icon">⚡</span>
            <span>Gen Speed:</span>
            <span class="metric-val">${metrics.fps_generated} fps</span>
        </div>` : ''}
        ${metrics.total_frames !== undefined ? `
        <div class="metric" data-tooltip="Total Video Frames">
            <span class="metric-icon">🎞️</span>
            <span>Frames:</span>
            <span class="metric-val">${metrics.total_frames}</span>
        </div>` : ''}
        ${metrics.resolution !== undefined ? `
        <div class="metric" data-tooltip="Video Output Resolution">
            <span class="metric-icon">📐</span>
            <span>Res:</span>
            <span class="metric-val">${metrics.resolution}</span>
        </div>` : ''}
        ${metrics.peak_memory_gb !== undefined ? `
        <div class="metric" data-tooltip="Peak Unified Memory Footprint">
            <span class="metric-icon">💾</span>
            <span>Peak VRAM:</span>
            <span class="metric-val">${metrics.peak_memory_gb} GB</span>
        </div>` : ''}
    `;
}

/**
 * Selects the preferred 3D model: currently active/selected 3D model, otherwise
 * prefers cached Apple FLiTo over Hunyuan3D-2.1.
 */
function resolvePreferred3DModel() {
    if (is3DModelName(activeModel)) return activeModel;
    if (active3DModel) return active3DModel;
    if (modelSelect && modelSelect.options) {
        let fallback3D = "";
        for (const opt of modelSelect.options) {
            const val = opt.value || "";
            if (val.toLowerCase().includes("flito")) return val;
            if (!fallback3D && is3DModelName(val)) fallback3D = val;
        }
        if (fallback3D) return fallback3D;
    }
    return "dgrauet/hunyuan3d-2.1-mlx";
}

/**
 * Converts reference 2D image into a 3D asset (FLiTo Gaussians + SDF mesh, or Hunyuan3D mesh).
 * @param {string} imageUrl
 */
export async function convertTo3D(imageUrl) {
    const session = getActiveSession();
    if (!session) return;

    const chosen3DModel = resolvePreferred3DModel();
    const isFlitoSelected = chosen3DModel.toLowerCase().includes("flito");

    // Append user action message
    const userMsg = {
        role: "user",
        content: `Convert reference image to 3D mesh: ${imageUrl}`,
        timestamp: Date.now()
    };
    session.messages.push(userMsg);

    const qualitySelect = document.getElementById("threed-quality-select");
    const isPbr = qualitySelect ? (qualitySelect.value === "pbr") : false;

    const assistantMsg = {
        role: "assistant",
        content: isFlitoSelected
            ? "Synthesizing 3D Gaussians & SDF mesh via Apple FLiTo (~15s)..."
            : (isPbr
                ? "Synthesizing watertight 3D geometry & multi-view PBR textures via Hunyuan3D 2.1 (~10m)..."
                : "Synthesizing watertight 3D geometry via Hunyuan3D 2.1 (Fast Direct Bake)..."),
        is3D: true,
        loading: true,
        timestamp: Date.now()
    };
    session.messages.push(assistantMsg);
    saveSessionsState();
    renderSessionMessages(session.id);

    try {
        const paintResSelect = document.getElementById("threed-paint-res-select");
        const paintRes = paintResSelect ? parseInt(paintResSelect.value) : 512;
        const texResSelect = document.getElementById("threed-texture-res-select");
        const texRes = texResSelect ? parseInt(texResSelect.value) : 2048;

        const payload = {
            model: chosen3DModel,
            image: imageUrl,
            steps: isFlitoSelected ? null : 30,
            guidance_scale: 5.0,
            octree_resolution: isFlitoSelected ? 64 : 256,
            target_face_count: 35000,
            auto_remove_bg: true,
            pbr_paint: isFlitoSelected ? false : isPbr,
            sdf_mesh: true,
            paint_resolution: paintRes || 512,
            texture_resolution: texRes || 2048,
            export_formats: isFlitoSelected ? ["glb", "ply", "spz", "usdz"] : ["glb", "usdz"],
        };
        const resp = await withSplatPause(() => generate3DApi(payload));
        const item = resp.data && resp.data.length > 0 ? resp.data[0] : {};
        assistantMsg.loading = false;
        assistantMsg.model3DItem = item;
        assistantMsg.metrics = resp.tpm_metrics;
        assistantMsg.content = isFlitoSelected
            ? `Generated FLiTo 3D asset (${(resp.tpm_metrics.gaussian_count || 0).toLocaleString()} Gaussians, ${(resp.tpm_metrics.faces || 0).toLocaleString()} mesh faces) in ${resp.tpm_metrics.generation_time_s}s.`
            : `Generated watertight 3D asset (${resp.tpm_metrics.faces.toLocaleString()} faces, ${resp.tpm_metrics.vertices.toLocaleString()} vertices) in ${resp.tpm_metrics.generation_time_s}s.`;
    } catch (err) {
        assistantMsg.loading = false;
        assistantMsg.content = `❌ 3D Generation Error: ${err.message}`;
    }

    saveSessionsState();
    renderSessionMessages(session.id);
}

// Bind to window for HTML click handlers
window.convertTo3D = convertTo3D;

/**
 * Attaches an existing image as the source for Image-to-Video remixing.
 * Selects an LTX-2.5/video model in the dropdown if present, otherwise prefixes /remix.
 * @param {string} imageUrl
 */
export function remixImageToVideo(imageUrl) {
    attachReferenceImage(imageUrl, "Video Remix Source", { allowVideoRemix: true });
    if (modelSelect && modelSelect.options) {
        let chosen = "";
        for (const opt of modelSelect.options) {
            const val = (opt.value || "").toLowerCase();
            if (val.includes("ltx-2.5") || val.includes("ltx2.5")) {
                chosen = opt.value;
                break;
            }
            if (!chosen && isVideoModelName(opt.value)) {
                chosen = opt.value;
            }
        }
        if (chosen && modelSelect.value !== chosen) {
            modelSelect.value = chosen;
            modelSelect.dispatchEvent(new Event("change"));
        }
    }
    if (userInput && !userInput.value.trim().startsWith("/remix")) {
        userInput.value = `/remix ${userInput.value}`.trimStart();
    }
    if (userInput) {
        userInput.focus();
    }
}
window.remixImageToVideo = remixImageToVideo;

/**
 * Renders a previewed & user-edited Director treatment directly (using custom_motion_prompt / custom_anchor_prompt).
 * @param {string} planId
 */
export async function renderPlannedTreatment(planId) {
    const entry = pendingDirectorPlans.get(planId);
    if (!entry) return;
    const motionEl = document.getElementById(`plan-motion-${planId}`);
    const anchorEl = document.getElementById(`plan-anchor-${planId}`);
    const editedMotion = motionEl ? motionEl.value.trim() : entry.treatment.motion_prompt;
    const editedAnchor = anchorEl ? anchorEl.value.trim() : null;

    const assistantMsgDiv = document.createElement("div");
    assistantMsgDiv.className = "message assistant";
    const contentDiv = document.createElement("div");
    contentDiv.className = "message-body";
    contentDiv.innerHTML = `<span class="typing-status-pill"><span>🎬</span><span id="plan-render-progress-${planId}">Rendering edited Director treatment...</span><span class="typing-status-dots"><span class="dot"></span><span class="dot"></span><span class="dot"></span></span></span>`;
    const metricsDiv = document.createElement("div");
    metricsDiv.className = "metrics-bar";
    metricsDiv.style.display = "none";
    assistantMsgDiv.appendChild(contentDiv);
    assistantMsgDiv.appendChild(metricsDiv);
    chatContainer.appendChild(assistantMsgDiv);
    chatContainer.scrollTop = chatContainer.scrollHeight;

    try {
        const reqPayload = {
            ...entry.payload,
            custom_motion_prompt: editedMotion,
            custom_anchor_prompt: editedAnchor,
            async_mode: true,
        };
        const initResp = await generateDirectorSceneApi(reqPayload);
        let taskStatus = initResp;
        pauseAllSplatViewers();
        try {
            while (taskStatus.status === "processing" || taskStatus.status === "pending") {
                await new Promise(r => setTimeout(r, 1500));
                taskStatus = await getDirectorTaskApi(initResp.task_id);
                const progEl = document.getElementById(`plan-render-progress-${planId}`);
                if (progEl) {
                    const pct = Math.round((taskStatus.progress || 0) * 100);
                    progEl.textContent = `🎬 Director Render [${taskStatus.stage || "processing"}] (${pct}%)...`;
                }
            }
        } finally {
            resumeAllSplatViewers();
        }
        if (taskStatus.status === "failed") {
            throw new Error(taskStatus.error || "Director scene render failed");
        }
        const metrics = taskStatus.tpm_metrics || {};
        const summaryText = `AI Video Director rendered planned treatment (${metrics.total_frames || reqPayload.num_frames} frames) in ${metrics.generation_time_s || 0}s.`;
        contentDiv.innerHTML = `<div style="margin-bottom: 8px; font-size: 13.5px; color: var(--text-secondary);">${escapeHtml(summaryText)}</div>` + buildDirectorCardHtml(taskStatus.director_treatment || entry.treatment, taskStatus.anchor_image_url, { video_url: taskStatus.video_url }, metrics);
        metricsDiv.innerHTML = buildVideoMetricsHtml(metrics, taskStatus.model || reqPayload.video_model);
        metricsDiv.style.display = "flex";
    } catch (err) {
        contentDiv.innerHTML = `<span style="color: var(--danger);">❌ Director Render Error: ${escapeHtml(err.message)}</span>`;
    }
}
window.renderPlannedTreatment = renderPlannedTreatment;

/**
 * Renders a previewed & user-edited multi-shot Storyboard via POST /v1/video/director/chain?async=true.
 * @param {string} sbId
 */
export async function renderPlannedStoryboard(sbId) {
    const entry = pendingStoryboards.get(sbId);
    if (!entry) return;
    const sb = entry.storyboard;
    const editedShots = (sb.shots || []).map((s, idx) => {
        const ta = document.getElementById(`sb-shot-${sbId}-${idx}`);
        return { ...s, prompt: ta ? ta.value.trim() : s.prompt };
    });

    const assistantMsgDiv = document.createElement("div");
    assistantMsgDiv.className = "message assistant";
    const contentDiv = document.createElement("div");
    contentDiv.className = "message-body";
    contentDiv.innerHTML = `<span class="typing-status-pill"><span>🎞️</span><span id="sb-render-progress-${sbId}">Rendering ${editedShots.length}-shot chained sequence...</span><span class="typing-status-dots"><span class="dot"></span><span class="dot"></span><span class="dot"></span></span></span>`;
    assistantMsgDiv.appendChild(contentDiv);
    chatContainer.appendChild(assistantMsgDiv);
    chatContainer.scrollTop = chatContainer.scrollHeight;

    try {
        const chainPayload = {
            narrative_concept: sb.narrative_concept,
            style_prefix: sb.style_prefix || null,
            characters: sb.characters || null,
            shots: editedShots,
            model: entry.model,
            resolution: entry.resolution,
            fps: entry.fps,
            async_mode: true,
        };
        const initResp = await chainDirectorApi(chainPayload);
        let taskStatus = initResp;
        pauseAllSplatViewers();
        try {
            while (taskStatus.status === "processing" || taskStatus.status === "pending") {
                await new Promise(r => setTimeout(r, 2000));
                taskStatus = await getChainedTaskApi(initResp.task_id);
                const progEl = document.getElementById(`sb-render-progress-${sbId}`);
                if (progEl) {
                    const pct = Math.round((taskStatus.progress || 0) * 100);
                    progEl.textContent = `🎞️ Chained Storyboard (${pct}%)...`;
                }
            }
        } finally {
            resumeAllSplatViewers();
        }
        if (taskStatus.status === "failed") {
            throw new Error(taskStatus.error || "Chained sequence failed");
        }
        const videoUrl = taskStatus.master_video_url || "";
        contentDiv.innerHTML = `
            <div style="margin-bottom: 8px; font-size: 13.5px; color: var(--text-secondary);">🎞️ Storyboard sequence completed (${editedShots.length} shots, ${taskStatus.total_duration_s || 0}s).</div>
            <div style="max-width: 580px; border-radius: 12px; overflow: hidden; border: 1px solid var(--border); background: #000;">
                <video src="${videoUrl}" controls autoplay loop playsinline style="width: 100%; display: block;"></video>
            </div>
            <div class="image-actions" style="display: flex; justify-content: flex-end; gap: 8px; margin-top: 8px;">
                <a href="${videoUrl}" target="_blank" class="img-action-btn">🎬 Popout Video</a>
                <a href="${videoUrl}" download="storyboard_sequence.mp4" class="img-action-btn">⬇️ Download MP4</a>
            </div>
        `;
    } catch (err) {
        contentDiv.innerHTML = `<span style="color: var(--danger);">❌ Storyboard Render Error: ${escapeHtml(err.message)}</span>`;
    }
}
window.renderPlannedStoryboard = renderPlannedStoryboard;

/**
 * Builds HTML for image generation metrics bar.
 */
export function buildImageMetricsHtml(metrics = {}, modelDisplayName = "") {
    const model = modelDisplayName || (metrics.model ? metrics.model.split("/").pop() : "");
    return `
        ${model ? `
        <div class="metric" data-tooltip="Model used for this generation run">
            <span class="metric-icon">🤖</span>
            <span class="metric-val" style="color: var(--primary);">${escapeHtml(model)}</span>
        </div>` : ''}
        ${metrics.generation_time_s !== undefined ? `
        <div class="metric" data-tooltip="Total Image Generation Latency">
            <span class="metric-icon">⏱️</span>
            <span>Latency:</span>
            <span class="metric-val">${metrics.generation_time_s}s</span>
        </div>` : ''}
        ${metrics.steps !== undefined ? `
        <div class="metric" data-tooltip="Denoising flow steps & step rate">
            <span class="metric-icon">🎨</span>
            <span>Steps:</span>
            <span class="metric-val">${metrics.steps} ${metrics.step_time_s !== undefined ? `(${metrics.step_time_s}s/step)` : ''}</span>
        </div>` : ''}
        ${metrics.width && metrics.height ? `
        <div class="metric" data-tooltip="Image Canvas Resolution">
            <span class="metric-icon">📐</span>
            <span>Size:</span>
            <span class="metric-val">${metrics.width}x${metrics.height}</span>
        </div>` : ''}
        ${(metrics.active_memory_gb !== undefined || metrics.peak_memory_gb !== undefined) ? `
        <div class="metric" data-tooltip="Active Unified Memory currently allocated by MLX model weights and generation buffers">
            <span class="metric-icon">💾</span>
            <span>Memory:</span>
            <span class="metric-val">${metrics.active_memory_gb || metrics.peak_memory_gb} GB</span>
        </div>` : ''}
    `;
}

/**
 * Builds HTML for LLM completion metrics bar.
 */
export function buildChatMetricsHtml(metrics = {}, usage = {}) {
    const promptTokens = (usage && usage.prompt_tokens) || metrics.prompt_tokens || 0;
    const genTokens = (usage && usage.completion_tokens) || metrics.generation_tokens || 0;
    
    let specBadge = "";
    if (metrics.speculation_mode && metrics.speculation_mode !== "none") {
        const accPercent = metrics.acceptance_rate !== undefined ? (metrics.acceptance_rate * 100).toFixed(1) : null;
        specBadge = `
            <div class="metric metric-accent" data-tooltip="Speculative Decoding (${metrics.speculation_mode.toUpperCase()}) Token Acceptance Rate">
                <span class="metric-icon">🎯</span>
                <span>Speculation:</span>
                <span class="metric-val">${metrics.speculation_mode.toUpperCase()}${accPercent ? ` (${accPercent}% acc)` : ''}</span>
            </div>
        `;
    }
    
    return `
        ${metrics.tps !== undefined ? `
        <div class="metric" data-tooltip="Generation Throughput (tokens generated per second during response)">
            <span class="metric-icon">⚡</span>
            <span>Speed:</span>
            <span class="metric-val">${metrics.tps} tok/s</span>
        </div>` : ''}
        ${metrics.ttft_ms !== undefined ? `
        <div class="metric" data-tooltip="Time-To-First-Token: Latency from request to emitting the first token">
            <span class="metric-icon">⏱️</span>
            <span>TTFT:</span>
            <span class="metric-val">${metrics.ttft_ms} ms</span>
        </div>` : ''}
        ${metrics.prompt_tps !== undefined ? `
        <div class="metric" data-tooltip="Prompt Ingestion Speed & Token Length">
            <span class="metric-icon">📥</span>
            <span>Prompt:</span>
            <span class="metric-val">${promptTokens ? promptTokens + ' tok @ ' : ''}${metrics.prompt_tps} tok/s</span>
        </div>` : ''}
        ${genTokens ? `
        <div class="metric" data-tooltip="Total Output Tokens Generated">
            <span class="metric-icon">📝</span>
            <span>Output:</span>
            <span class="metric-val">${genTokens} tokens</span>
        </div>` : ''}
        ${specBadge}
        ${(metrics.active_memory_gb !== undefined || metrics.peak_memory_gb !== undefined) ? `
        <div class="metric" data-tooltip="Active Unified Memory currently allocated by MLX model weights & KV cache">
            <span class="metric-icon">💾</span>
            <span>Memory:</span>
            <span class="metric-val">${metrics.active_memory_gb || metrics.peak_memory_gb} GB</span>
        </div>` : ''}
    `;
}

/**
 * Renders all messages of a given session in the chat view.
 * @param {string} sessionId
 */
export function renderSessionMessages(sessionId) {
    if (!chatContainer) return;
    disposeAllSplatViewers();
    chatContainer.innerHTML = "";

    const session = chatSessions.find(s => s.id === sessionId);
    if (!session || !session.messages || session.messages.length === 0) {
        const welcomeDiv = document.createElement("div");
        welcomeDiv.className = "message assistant";
        if (activeModel) {
            const isImg = isImageModelName(activeModel);
            welcomeDiv.innerHTML = isImg
                ? `Ready to generate visuals with <strong>${escapeHtml(activeModel)}</strong>! Type a prompt or enter <code>/image &lt;prompt&gt;</code>.`
                : `Ready for conversation with <strong>${escapeHtml(activeModel)}</strong>. Ask anything!`;
        } else {
            welcomeDiv.innerHTML = `Hello! Load a model from the sidebar to begin testing. TPM-MLX utilizes pre-allocated static KV caches, native MTP heads, and optimized zero-sync pipelines to achieve maximum tokens-per-second.`;
        }
        chatContainer.appendChild(welcomeDiv);
        return;
    }

    for (const msg of session.messages) {
        if (msg.role === "user") {
            const userMsgDiv = document.createElement("div");
            userMsgDiv.className = "message user";

            if (msg.referenceImage) {
                const refThumb = document.createElement("img");
                refThumb.src = msg.referenceImage;
                refThumb.style.maxWidth = "160px";
                refThumb.style.maxHeight = "160px";
                refThumb.style.borderRadius = "8px";
                refThumb.style.display = "block";
                refThumb.style.marginBottom = "8px";
                refThumb.style.border = "1px solid rgba(255, 255, 255, 0.2)";
                userMsgDiv.appendChild(refThumb);
            }

            const textSpan = document.createElement("span");
            let userText = "";
            if (typeof msg.content === "string") {
                userText = msg.content;
            } else if (Array.isArray(msg.content)) {
                const txtObj = msg.content.find(p => p.type === "text");
                userText = txtObj ? txtObj.text : "";
            }
            textSpan.textContent = userText;
            userMsgDiv.appendChild(textSpan);
            chatContainer.appendChild(userMsgDiv);
        } else if (msg.role === "assistant") {
            const assistantMsgDiv = document.createElement("div");
            assistantMsgDiv.className = "message assistant";

            const contentDiv = document.createElement("div");
            contentDiv.className = "message-body";

            if (msg.isVideo && msg.videoItem) {
                const descHtml = msg.content ? `<div style="margin-bottom: 8px; font-size: 13.5px; color: var(--text-secondary);">${escapeHtml(msg.content)}</div>` : "";
                if (msg.directorTreatment) {
                    contentDiv.innerHTML = descHtml + buildDirectorCardHtml(msg.directorTreatment, msg.anchorImageUrl, msg.videoItem, msg.metrics);
                } else {
                    contentDiv.innerHTML = descHtml + buildVideoCardHtml(msg.videoItem, msg.metrics);
                }
            } else if (msg.is3D && msg.model3DItem) {
                const descHtml = msg.content ? `<div style="margin-bottom: 8px; font-size: 13.5px; color: var(--text-secondary);">${escapeHtml(msg.content)}</div>` : "";
                contentDiv.innerHTML = descHtml + build3DCardHtml(msg.model3DItem, msg.metrics);
            } else if (msg.isImageGen && msg.imageUrl) {
                contentDiv.innerHTML = buildImageCardHtml({
                    url: msg.imageUrl,
                    imagePrompt: msg.imagePrompt || "",
                    revisedPrompt: msg.revisedPrompt || "",
                    supportsEdit: msg.supportsEdit !== undefined ? msg.supportsEdit : true
                });
            } else {
                contentDiv.innerHTML = formatMessageHtml(msg.content || "");
            }
            assistantMsgDiv.appendChild(contentDiv);

            if (msg.metrics) {
                const metricsDiv = document.createElement("div");
                metricsDiv.className = "metrics-bar";
                if (msg.isVideo) {
                    metricsDiv.innerHTML = buildVideoMetricsHtml(msg.metrics, msg.videoModel || null);
                } else if (msg.is3D) {
                    metricsDiv.innerHTML = build3DMetricsHtml(msg.metrics);
                } else if (msg.isImageGen) {
                    metricsDiv.innerHTML = buildImageMetricsHtml(msg.metrics, msg.modelDisplayName);
                } else {
                    metricsDiv.innerHTML = buildChatMetricsHtml(msg.metrics, msg.usage);
                }
                assistantMsgDiv.appendChild(metricsDiv);
            }

            chatContainer.appendChild(assistantMsgDiv);
        }
    }

    chatContainer.scrollTop = chatContainer.scrollHeight;
}

/**
 * Fetches available models and populates dropdowns.
 */
export async function fetchModels() {
    try {
        const data = await fetchModelsApi();
        cachedModelsList = data.data || [];
        activeModel = data.active_model || "";
        activeDraftModel = data.active_draft_model || null;
        activeImageModel = data.active_image_model || null;
        active3DModel = data.active_3d_model || null;

        modelSelect.innerHTML = "";
        draftSelect.innerHTML = `
            <option value="__AUTO__">✨ Auto-Detect Companion</option>
            <option value="__NONE__">🚫 None (Single-Token)</option>
        `;
        
        const textOptGroup = document.createElement("optgroup");
        textOptGroup.label = "💬 Text & Vision LLMs";

        const videoOptGroup = document.createElement("optgroup");
        videoOptGroup.label = "🎬 Video Generation Models";

        const imageOptGroup = document.createElement("optgroup");
        imageOptGroup.label = "🎨 Image Generation Models";

        const threedOptGroup = document.createElement("optgroup");
        threedOptGroup.label = "🧊 3D Models";
        
        const draftOptGroup = document.createElement("optgroup");
        draftOptGroup.label = "⚡ Available Draft / MTP Assistants";

        let activeFound = false;

        cachedModelsList.forEach(m => {
            const isVideo = m.is_video || isVideoModelName(m.id);
            const is3D = !isVideo && (m.is_3d || is3DModelName(m.id));
            const isImage = !isVideo && !is3D && (m.is_image || isImageModelName(m.id));
            const isDraft = !isVideo && !is3D && !isImage && (m.is_draft || m.id.toLowerCase().includes("assistant") || m.id.toLowerCase().includes("-mtp"));
            
            if (isDraft) {
                const opt = document.createElement("option");
                opt.value = m.id;
                opt.title = m.id;
                const isDraftActive = !isImageModelName(activeModel) && !is3DModelName(activeModel) && (activeDraftModel === m.id || (m.active && m.active_type === "draft"));
                opt.textContent = formatModelDisplayLabel(m.id, isDraftActive);
                if (isDraftActive) opt.selected = true;
                draftOptGroup.appendChild(opt);
            } else if (isVideo) {
                const opt = document.createElement("option");
                opt.value = m.id;
                opt.title = m.id;
                const isVidActive = (activeModel === m.id);
                opt.textContent = formatModelDisplayLabel(m.id, isVidActive);
                if (activeModel === m.id) {
                    opt.selected = true;
                    activeFound = true;
                }
                videoOptGroup.appendChild(opt);
            } else if (is3D) {
                const opt = document.createElement("option");
                opt.value = m.id;
                opt.title = m.id;
                const is3DActive = (activeModel === m.id);
                opt.textContent = formatModelDisplayLabel(m.id, is3DActive);
                if (activeModel === m.id) {
                    opt.selected = true;
                    activeFound = true;
                }
                threedOptGroup.appendChild(opt);
            } else if (isImage) {
                const opt = document.createElement("option");
                opt.value = m.id;
                opt.title = m.id;
                const isImgActive = (activeModel === m.id);
                opt.textContent = formatModelDisplayLabel(m.id, isImgActive);
                if (activeModel === m.id) {
                    opt.selected = true;
                    activeFound = true;
                }
                imageOptGroup.appendChild(opt);
            } else {
                const opt = document.createElement("option");
                opt.value = m.id;
                opt.title = m.id;
                const isTxtActive = (activeModel === m.id);
                opt.textContent = formatModelDisplayLabel(m.id, isTxtActive);
                if (activeModel === m.id) {
                    opt.selected = true;
                    activeFound = true;
                    if (m.max_kv_size) kvSizeInput.value = m.max_kv_size;
                }
                textOptGroup.appendChild(opt);
            }
        });

        const customBaseOpt = document.createElement("option");
        customBaseOpt.value = "__CUSTOM__";
        customBaseOpt.textContent = "✏️ Enter Custom Model HF ID...";
        modelSelect.appendChild(textOptGroup);
        if (videoOptGroup.children.length > 0) {
            modelSelect.appendChild(videoOptGroup);
        }
        modelSelect.appendChild(imageOptGroup);
        if (threedOptGroup.children.length > 0) {
            modelSelect.appendChild(threedOptGroup);
        }
        modelSelect.appendChild(customBaseOpt);

        const customDraftOpt = document.createElement("option");
        customDraftOpt.value = "__CUSTOM__";
        customDraftOpt.textContent = "✏️ Enter Custom Draft HF ID...";
        draftOptGroup.appendChild(customDraftOpt);
        draftSelect.appendChild(draftOptGroup);

        // Explicitly set modelSelect.value and draftSelect.value after DOM elements are appended
        if (activeModel) {
            modelSelect.value = activeModel;
        }
        if (isImageModelName(activeModel) || is3DModelName(activeModel)) {
            draftSelect.value = "__NONE__";
        } else if (activeDraftModel) {
            draftSelect.value = activeDraftModel;
        } else {
            draftSelect.value = "__AUTO__";
        }

        handleModelSelectionChange();

        if (data.is_loading) {
            const elapsedStr = data.loading_elapsed_s ? ` (${data.loading_elapsed_s}s)` : "";
            updateServerStatus("loading", "#fbbf24", `Loading Model${elapsedStr}...`);
            loadModelBtn.disabled = true;
            loadModelBtn.textContent = "Loading Model...";
            currentModelHeader.textContent = `Loading ${data.loading_model || "Model"}...`;
            setTimeout(fetchModels, 2000);
        } else if (activeFound || activeModel) {
            loadModelBtn.disabled = false;
            loadModelBtn.textContent = "Load Model";
            updateHeaderBadge(activeModel, activeDraftModel, data.speculation_mode, data.has_mtp, data.num_draft_tokens, data.backend);
            userInput.disabled = false;
            sendBtn.disabled = false;
            if (uploadBtn) uploadBtn.disabled = false;
            ensureInputPlaceholder();
            updateServerStatus("connected", "#10b981", "Server Connected");
        } else {
            loadModelBtn.disabled = false;
            loadModelBtn.textContent = "Load Model";
            currentModelHeader.textContent = "Select and Load a Model";
            ensureInputPlaceholder();
            updateServerStatus("connected", "#10b981", "Server Connected");
        }
    } catch (err) {
        console.error("Error loading models:", err);
        updateServerStatus("failed", "#ef4444", "Connection Failed");
    }
}

/**
 * Handles Model Loading submission
 */
async function handleLoadModel() {
    let selectedModel = modelSelect.value;
    if (selectedModel === "__CUSTOM__") {
        selectedModel = customModelInput.value.trim();
    }
    if (!selectedModel) {
        alert("Please select or enter a base model name.");
        return;
    }

    const is3D = is3DModelName(selectedModel);
    const isImage = !is3D && isImageModelName(selectedModel);

    let selectedDraft = null;
    if (!isImage && !is3D) {
        selectedDraft = draftSelect.value;
        if (selectedDraft === "__CUSTOM__") {
            selectedDraft = customDraftInput.value.trim();
        } else if (selectedDraft === "__NONE__") {
            selectedDraft = null;
        } else if (selectedDraft === "__AUTO__") {
            const lower = selectedModel.toLowerCase();
            const cleanBase = lower.replace(/^.*?\//, "").replace(/-4bit|-8bit|-bf16|-fp16|-it|-instruct/g, "");
            let autoFound = null;
            for (let i = 0; i < draftSelect.options.length; i++) {
                const optVal = draftSelect.options[i].value;
                const optLower = optVal.toLowerCase();
                if (optVal === "__AUTO__" || optVal === "__NONE__" || optVal === "__CUSTOM__") continue;
                const cleanDraft = optLower.replace(/^.*?\//, "").replace(/-4bit|-8bit|-bf16|-fp16|-it|-instruct/g, "");
                const draftWithoutTag = cleanDraft.replace(/-mtp|-assistant|_mtp|_assistant/g, "");
                if (draftWithoutTag === cleanBase || cleanDraft.includes(cleanBase)) {
                    autoFound = optVal;
                    break;
                }
                const baseTokens = cleanBase.split(/[-_]/).filter(t => t.length > 0);
                const draftTokens = optLower.split(/[-_/]/).filter(t => t.length > 0);
                if (baseTokens.every(tok => draftTokens.includes(tok)) && draftTokens.some(t => t.includes("mtp") || t.includes("assistant"))) {
                    autoFound = optVal;
                    break;
                }
            }
            selectedDraft = autoFound;
        }

        // Cross-family mismatch guard to prevent invalid drafter pairing crashes
        if (selectedDraft && selectedDraft !== "__NONE__" && selectedDraft !== "__AUTO__") {
            const baseLower = selectedModel.toLowerCase();
            const draftLower = selectedDraft.toLowerCase();
            if (baseLower.includes("qwen") && !draftLower.includes("qwen")) {
                console.warn("Mismatched draft assistant detected for Qwen base, resetting draft to null");
                selectedDraft = null;
            } else if (baseLower.includes("gemma") && !draftLower.includes("gemma")) {
                console.warn("Mismatched draft assistant detected for Gemma base, resetting draft to null");
                selectedDraft = null;
            } else if (baseLower.includes("bonsai") && (draftLower.includes("gemma") || draftLower.includes("qwen"))) {
                console.warn("Mismatched draft assistant detected for Bonsai base, resetting draft to null");
                selectedDraft = null;
            }
        }
    }

    const kvSize = parseInt(kvSizeInput.value) || 4096;
    const draftTokensVal = draftTokensSelect.value ? parseInt(draftTokensSelect.value) : null;

    loadModelBtn.disabled = true;
    loadModelBtn.textContent = "Loading Model...";
    updateServerStatus("loading", "#fbbf24", "Loading Model...");

    try {
        const res = await loadModelApi({
            model: selectedModel,
            draft_model: (isImage || is3D) ? null : selectedDraft,
            max_kv_size: (isImage || is3D) ? null : kvSize,
            num_draft_tokens: (isImage || is3D) ? null : draftTokensVal,
            enable_mtp: !(isImage || is3D),
        });

        activeModel = res.model || selectedModel;
        activeDraftModel = res.draft_model;
        updateHeaderBadge(activeModel, activeDraftModel, res.speculation_mode, res.has_mtp, res.num_draft_tokens, res.backend);
        updateServerStatus("loaded", "#10b981", "Model Loaded");
        userInput.disabled = false;
        sendBtn.disabled = false;
        if (uploadBtn) uploadBtn.disabled = false;
        if (isMobileView()) closeSidebar();

        const is3DRes = res.is_3d || (res.backend === "3d") || is3DModelName(activeModel);
        const isImg = !is3DRes && (res.is_image || (res.backend === "image") || isImageModelName(activeModel));
        ensureInputPlaceholder();

        const currentSession = getActiveSession();
        if (currentSession) {
            currentSession.model = activeModel;
            if (is3DRes && currentSession.messages.length === 0) {
                currentSession.type = "3d";
            } else if (isImg && currentSession.messages.length === 0) {
                currentSession.type = "image";
            }
            saveSessionsState();
            renderSessionsList();

            if (currentSession.messages.length === 0) {
                renderSessionMessages(currentSession.id);
            } else {
                const specInfo = isImg 
                    ? "for Flow Matching Image Generation" 
                    : (res.speculation_mode === "mtp" 
                        ? `with MTP Acceleration (${res.num_draft_tokens || 3} tokens)` 
                        : (res.draft_model ? `with draft assistant ${res.draft_model}` : "in standard single-token mode"));
                const noticeDiv = document.createElement("div");
                noticeDiv.className = "message assistant";
                noticeDiv.style.opacity = "0.85";
                noticeDiv.innerHTML = `Switched model to <strong>${escapeHtml(activeModel)}</strong> ${specInfo}.`;
                chatContainer.appendChild(noticeDiv);
                chatContainer.scrollTop = chatContainer.scrollHeight;
            }
        }
    } catch (err) {
        alert("Error loading model: " + err.message);
        updateServerStatus("failed", "#ef4444", "Load Failed");
    } finally {
        loadModelBtn.disabled = false;
        loadModelBtn.textContent = "Load Model";
        fetchModels();
    }
}

/**
 * Handles manually ejecting active idle models from memory.
 */
export async function handleUnloadModels() {
    if (!unloadModelBtn) return;
    unloadModelBtn.disabled = true;
    unloadModelBtn.textContent = "Freeing...";

    try {
        const res = await unloadModelsApi("all");
        const freed = res.freed_memory_gb || 0;
        const active = res.active_memory_gb || 0;

        if (statusText) statusText.textContent = `RAM Freed (${active} GB Active)`;
        if (headerSpeculationBadge) {
            headerSpeculationBadge.textContent = "💤 Idle (RAM Cleared)";
            headerSpeculationBadge.style.background = "rgba(100, 116, 139, 0.15)";
            headerSpeculationBadge.style.color = "#94a3b8";
            headerSpeculationBadge.style.borderColor = "rgba(100, 116, 139, 0.3)";
        }

        unloadModelBtn.textContent = `Freed ${freed} GB!`;
        setTimeout(() => {
            if (unloadModelBtn) {
                unloadModelBtn.disabled = false;
                unloadModelBtn.textContent = "🧹 Free RAM";
            }
        }, 2200);
        fetchModels();
    } catch (err) {
        console.error("Failed to unload models:", err);
        alert(`Could not free RAM: ${err.message}`);
        if (unloadModelBtn) {
            unloadModelBtn.disabled = false;
            unloadModelBtn.textContent = "🧹 Free RAM";
        }
    }
}

/**
 * Handles sending user prompts and receiving stream responses / images
 */
export async function sendMessage() {
    const userText = userInput.value.trim();
    if (!userText || userInput.disabled) return;

    let session = getActiveSession();
    if (!session) {
        session = createNewSession(activeModel, false);
    }

    const userMsgDiv = document.createElement("div");
    userMsgDiv.className = "message user";
    
    const currentRefUrl = attachedReferenceImageUrl;
    if (currentRefUrl) {
        const refThumb = document.createElement("img");
        refThumb.src = currentRefUrl;
        refThumb.style.maxWidth = "160px";
        refThumb.style.maxHeight = "160px";
        refThumb.style.borderRadius = "8px";
        refThumb.style.display = "block";
        refThumb.style.marginBottom = "8px";
        refThumb.style.border = "1px solid rgba(255, 255, 255, 0.2)";
        userMsgDiv.appendChild(refThumb);
    }

    const textSpan = document.createElement("span");
    textSpan.textContent = userText;
    userMsgDiv.appendChild(textSpan);
    chatContainer.appendChild(userMsgDiv);
    chatContainer.scrollTop = chatContainer.scrollHeight;

    userInput.value = "";
    userInput.style.height = "";
    userInput.disabled = true;
    sendBtn.disabled = true;

    const isPlanCmd = userText.startsWith("/plan");
    const isStoryboardCmd = userText.startsWith("/storyboard");
    const isDirectorCmd = userText.startsWith("/director") || userText.startsWith("/scene");
    const isRemixCmd = userText.startsWith("/remix");
    const isExplicitVideoCmd = userText.startsWith("/video") || userText.startsWith("/animate") || isDirectorCmd || isRemixCmd || isPlanCmd || isStoryboardCmd;
    const isCurrentVideoModel = isVideoModelName(activeModel) || (currentModelHeader.textContent && isVideoModelName(currentModelHeader.textContent));
    const routeToVideoEngine = isExplicitVideoCmd || isCurrentVideoModel;

    const isCurrent3DModel = !routeToVideoEngine && (is3DModelName(activeModel) || (currentModelHeader.textContent && is3DModelName(currentModelHeader.textContent)));
    const isExplicit3DCmd = !routeToVideoEngine && userText.startsWith("/3d");
    const routeTo3DEngine = isExplicit3DCmd || isCurrent3DModel;

    const isCurrentImageModel = !routeToVideoEngine && !routeTo3DEngine && (isImageModelName(activeModel) || (currentModelHeader.textContent && isImageModelName(currentModelHeader.textContent)));
    const isExplicitImageCmd = !routeToVideoEngine && !routeTo3DEngine && (userText.startsWith("/image") || userText.startsWith("/edit"));
    const routeToImageEngine = isExplicitImageCmd || isCurrentImageModel;

    let userContentPayload = userText;
    if (!routeToVideoEngine && !routeToImageEngine && !routeTo3DEngine && currentRefUrl) {
        const fullUrl = currentRefUrl.startsWith("http") || currentRefUrl.startsWith("data:")
            ? currentRefUrl
            : `${window.location.origin}${currentRefUrl}`;
        userContentPayload = [
            { type: "text", text: userText },
            { type: "image_url", image_url: { url: fullUrl } }
        ];
        clearAttachedReferenceImage();
    }

    session.messages.push({
        role: "user",
        content: userContentPayload,
        referenceImage: currentRefUrl || null,
        timestamp: Date.now()
    });
    autoTitleSession(session, userText, routeToImageEngine, routeTo3DEngine);
    saveSessionsState();
    renderSessionsList();

    const assistantMsgDiv = document.createElement("div");
    assistantMsgDiv.className = "message assistant";
    
    const contentDiv = document.createElement("div");
    contentDiv.className = "message-body";
    
    const loaderDiv = document.createElement("div");
    loaderDiv.className = "typing-loader";
    loaderDiv.innerHTML = '<span class="dot"></span><span class="dot"></span><span class="dot"></span>';
    contentDiv.appendChild(loaderDiv);
    
    const metricsDiv = document.createElement("div");
    metricsDiv.className = "metrics-bar";
    metricsDiv.style.display = "none";
    
    assistantMsgDiv.appendChild(contentDiv);
    assistantMsgDiv.appendChild(metricsDiv);
    chatContainer.appendChild(assistantMsgDiv);

    if (routeToVideoEngine) {
        const isDirectorMode = (directorModeToggle && directorModeToggle.checked) || isDirectorCmd;
        const videoPrompt = isExplicitVideoCmd
            ? userText.replace(/^\/(?:video|animate|director|scene|remix|plan|storyboard)\s*/i, "").trim()
            : userText.trim();
        const durationSelect = document.getElementById("video-duration-select");
        const resolutionSelect = document.getElementById("video-resolution-select");
        const remixModeSelect = document.getElementById("video-remix-mode-select");
        const numFrames = durationSelect ? parseInt(durationSelect.value) : 121;
        const selectedResolution = resolutionSelect ? resolutionSelect.value : "720p";
        const selectedRemixMode = (inlineRemixModeSelect && inlineRemixModeSelect.style.display !== "none" ? inlineRemixModeSelect.value : null)
            || (remixModeSelect ? remixModeSelect.value : "auto");
        const totalLatent = Math.ceil((numFrames + 3) / 4);
        const refImageForVideo = currentRefUrl;

        // Interactive Director Plan Preview (/plan)
        if (isPlanCmd) {
            let chosenVideoModel = "dgrauet/ltx-2.5-mlx-q4";
            const selVal = modelSelect.value;
            if (selVal && isVideoModelName(selVal)) chosenVideoModel = selVal;
            const isLtx = chosenVideoModel.toLowerCase().includes("ltx");
            const resMap = { "360p": [640, 384], "720p": [1280, 704], "1080p": [1920, 1024] };
            const [dirW, dirH] = resMap[selectedResolution] || [1280, 704];
            loaderDiv.innerHTML = `<span class="typing-status-pill"><span>📝</span><span>AI Director drafting cinematic treatment...</span><span class="typing-status-dots"><span class="dot"></span><span class="dot"></span><span class="dot"></span></span></span>`;
            try {
                const planPayload = {
                    scene_prompt: videoPrompt || "A cinematic shot at golden hour",
                    cinematography: getDirectorCinematographyPayload(),
                    video_model: chosenVideoModel,
                    width: dirW,
                    height: dirH,
                    num_frames: numFrames,
                    fps: isLtx ? 24 : 16,
                    skip_anchor: isLtx && !refImageForVideo,
                    native_audio: isLtx,
                    anchor_image_url: refImageForVideo || null,
                    remix_mode: selectedRemixMode,
                    enhance_prompt: getDirectorEnhanceMode(),
                };
                const treatment = await planDirectorSceneApi(planPayload);
                const planId = `plan_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
                pendingDirectorPlans.set(planId, { payload: planPayload, treatment });
                contentDiv.innerHTML = buildDirectorPlanPreviewHtml(planId, treatment, planPayload);
            } catch (err) {
                contentDiv.innerHTML = `<span style="color: var(--danger);">❌ Director Plan Error: ${escapeHtml(err.message)}</span>`;
            } finally {
                userInput.disabled = false;
                sendBtn.disabled = false;
                ensureInputPlaceholder();
                userInput.focus();
            }
            return;
        }

        // Interactive Multi-Shot Storyboard Preview (/storyboard)
        if (isStoryboardCmd) {
            let chosenVideoModel = "dgrauet/ltx-2.5-mlx-q4";
            const selVal = modelSelect.value;
            if (selVal && isVideoModelName(selVal)) chosenVideoModel = selVal;
            const cinema = getDirectorCinematographyPayload();
            loaderDiv.innerHTML = `<span class="typing-status-pill"><span>🎞️</span><span>AI Director authoring multi-shot storyboard...</span><span class="typing-status-dots"><span class="dot"></span><span class="dot"></span><span class="dot"></span></span></span>`;
            try {
                const sb = await storyboardDirectorApi({
                    narrative_concept: videoPrompt || "A quiet coastal sunrise turning into an energetic voyage",
                    num_shots: 3,
                    total_duration_s: 15.0,
                    style_prefix: cinema.visual_style || null,
                    model: chosenVideoModel,
                    audio_mood: cinema.audio_mood || null,
                    enhance_prompt: getDirectorEnhanceMode(),
                });
                const sbId = `sb_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
                pendingStoryboards.set(sbId, {
                    storyboard: sb,
                    model: chosenVideoModel,
                    resolution: selectedResolution,
                    fps: chosenVideoModel.toLowerCase().includes("ltx") ? 24 : 16,
                });
                contentDiv.innerHTML = buildStoryboardPreviewHtml(sbId, sb);
            } catch (err) {
                contentDiv.innerHTML = `<span style="color: var(--danger);">❌ Storyboard Error: ${escapeHtml(err.message)}</span>`;
            } finally {
                userInput.disabled = false;
                sendBtn.disabled = false;
                ensureInputPlaceholder();
                userInput.focus();
            }
            return;
        }

        // Route Image-to-Video Remix whenever an image is attached (or /remix command is used with an image)
        if (refImageForVideo) {
            let chosenRemixModel = "dgrauet/ltx-2.5-mlx-q4";
            const selVal = modelSelect.value;
            if (selVal && isVideoModelName(selVal)) {
                chosenRemixModel = selVal;
            }
            const isLtx = chosenRemixModel.toLowerCase().includes("ltx");
            const effFps = isLtx ? 24 : 16;
            const statusText = `🎬 Video Remix (${selectedRemixMode}): Preparing source image...`;
            loaderDiv.innerHTML = `<span class="typing-status-pill"><span>🎬</span><span id="video-progress-text">${statusText}</span><span class="typing-status-dots"><span class="dot"></span><span class="dot"></span><span class="dot"></span></span></span>`;
            clearAttachedReferenceImage();

            try {
                const remixPayload = {
                    image_url: refImageForVideo,
                    prompt: videoPrompt || "Animate this image with smooth cinematic camera motion",
                    remix_mode: selectedRemixMode,
                    model: chosenRemixModel,
                    cinematography: getDirectorCinematographyPayload(),
                    resolution: selectedResolution,
                    num_frames: numFrames,
                    fps: effFps,
                    native_audio: isLtx,
                    auto_aspect: true,
                    enhance_prompt: getDirectorEnhanceMode(),
                    async_mode: true
                };

                const initResp = await remixVideoApi(remixPayload);
                const taskId = initResp.task_id;

                let taskStatus = initResp;
                pauseAllSplatViewers();
                try {
                    while (taskStatus.status === "processing" || taskStatus.status === "pending") {
                        await new Promise(r => setTimeout(r, 1500));
                        taskStatus = await getDirectorTaskApi(taskId);
                        const progressTextEl = document.getElementById("video-progress-text");
                        if (progressTextEl) {
                            const pct = Math.round((taskStatus.progress || 0) * 100);
                            progressTextEl.textContent = `🎬 Video Remix [${taskStatus.stage || 'processing'}] (${pct}%)...`;
                        }
                    }
                } finally {
                    resumeAllSplatViewers();
                }

                if (taskStatus.status === "failed") {
                    throw new Error(taskStatus.error || "Video remix failed on backend");
                }

                const metrics = taskStatus.tpm_metrics || {};
                const summaryText = `Video Remix (${selectedRemixMode}) completed (${metrics.total_frames || numFrames} frames, ${metrics.resolution || selectedResolution} @ ${effFps} fps) in ${metrics.generation_time_s || 0}s.`;
                contentDiv.innerHTML = `<div style="margin-bottom: 8px; font-size: 13.5px; color: var(--text-secondary);">${escapeHtml(summaryText)}</div>` + buildDirectorCardHtml(taskStatus.director_treatment || {}, taskStatus.anchor_image_url || refImageForVideo, { video_url: taskStatus.video_url }, metrics);
                metricsDiv.innerHTML = buildVideoMetricsHtml(metrics, taskStatus.model || chosenRemixModel);
                metricsDiv.style.display = "flex";

                session.messages.push({
                    role: "assistant",
                    content: summaryText,
                    isVideo: true,
                    videoModel: taskStatus.model || chosenRemixModel,
                    videoItem: { video_url: taskStatus.video_url },
                    directorTreatment: taskStatus.director_treatment,
                    anchorImageUrl: taskStatus.anchor_image_url || refImageForVideo,
                    metrics: metrics,
                    timestamp: Date.now()
                });
                saveSessionsState();
            } catch (err) {
                contentDiv.innerHTML = `<span style="color: var(--danger);">❌ Video Remix Error: ${escapeHtml(err.message)}</span>`;
            } finally {
                userInput.disabled = false;
                sendBtn.disabled = false;
                ensureInputPlaceholder();
                userInput.focus();
            }
            return;
        }

        if (isRemixCmd) {
            contentDiv.innerHTML = `<span style="color: var(--danger);">⚠️ Please attach an image (or click "🎬 Remix to Video" on a generated image) to use <code>/remix</code>.</span>`;
            userInput.disabled = false;
            sendBtn.disabled = false;
            ensureInputPlaceholder();
            userInput.focus();
            return;
        }

        if (isDirectorMode) {
            let statusText = "🎬 AI Director: Analyzing scene & planning cinematography...";
            loaderDiv.innerHTML = `<span class="typing-status-pill"><span>🎬</span><span id="video-progress-text">${statusText}</span><span class="typing-status-dots"><span class="dot"></span><span class="dot"></span><span class="dot"></span></span></span>`;
            clearAttachedReferenceImage();

            try {
                const cinemaPayload = getDirectorCinematographyPayload();

                let chosenVideoModel = "dgrauet/ltx-2.5-mlx-q4";
                const selVal = modelSelect.value;
                if (selVal && isVideoModelName(selVal)) {
                    chosenVideoModel = selVal;
                }
                const isLtx = chosenVideoModel.toLowerCase().includes("ltx");

                const resMap = { "360p": [640, 384], "720p": [1280, 704], "1080p": [1920, 1024] };
                const [dirW, dirH] = resMap[selectedResolution] || [1280, 704];

                const dirPayload = {
                    scene_prompt: videoPrompt || "A warrior powering up to golden aura energy",
                    cinematography: cinemaPayload,
                    video_model: chosenVideoModel,
                    width: dirW,
                    height: dirH,
                    num_frames: numFrames,
                    fps: isLtx ? 24 : 16,
                    skip_anchor: isLtx,
                    native_audio: isLtx,
                    enhance_prompt: getDirectorEnhanceMode(),
                    async_mode: true
                };

                const initResp = await generateDirectorSceneApi(dirPayload);
                const taskId = initResp.task_id;

                let taskStatus = initResp;
                pauseAllSplatViewers();
                try {
                    while (taskStatus.status === "processing" || taskStatus.status === "pending") {
                        await new Promise(r => setTimeout(r, 1500));
                        taskStatus = await getDirectorTaskApi(taskId);
                        const progressTextEl = document.getElementById("video-progress-text");
                        if (progressTextEl) {
                            const pct = Math.round((taskStatus.progress || 0) * 100);
                            progressTextEl.textContent = `🎬 AI Director: [${taskStatus.stage || 'Synthesizing'}] (${pct}%)...`;
                        }
                    }
                } finally {
                    resumeAllSplatViewers();
                }

                if (taskStatus.status === "failed") {
                    throw new Error(taskStatus.error || "Director scene generation failed on backend");
                }

                const metrics = taskStatus.tpm_metrics || {};
                const summaryText = `AI Video Director completed scene (${metrics.total_frames || numFrames} frames @ 16 fps) in ${metrics.generation_time_s || 0}s (${metrics.fps_generated || 0} fps).`;
                contentDiv.innerHTML = `<div style="margin-bottom: 8px; font-size: 13.5px; color: var(--text-secondary);">${escapeHtml(summaryText)}</div>` + buildDirectorCardHtml(taskStatus.director_treatment || {}, taskStatus.anchor_image_url, { video_url: taskStatus.video_url }, metrics);
                metricsDiv.innerHTML = buildVideoMetricsHtml(metrics, taskStatus.model || chosenVideoModel);
                metricsDiv.style.display = "flex";

                session.messages.push({
                    role: "assistant",
                    content: summaryText,
                    isVideo: true,
                    videoModel: taskStatus.model || chosenVideoModel,
                    videoItem: { video_url: taskStatus.video_url },
                    directorTreatment: taskStatus.director_treatment,
                    anchorImageUrl: taskStatus.anchor_image_url,
                    metrics: metrics,
                    timestamp: Date.now()
                });
                saveSessionsState();
            } catch (err) {
                contentDiv.innerHTML = `<span style="color: var(--danger);">❌ Scene Director Error: ${escapeHtml(err.message)}</span>`;
            } finally {
                userInput.disabled = false;
                sendBtn.disabled = false;
                ensureInputPlaceholder();
                userInput.focus();
            }
            return;
        }

        let chosenModel = "apple/FastFrames-S";
        const selVal = modelSelect.value;
        if (selVal && isVideoModelName(selVal)) {
            chosenModel = selVal;
        }
        let statusText = `Synthesizing ${numFrames}-frame video with ${chosenModel.replace(/.*\//, '')}...`;
        loaderDiv.innerHTML = `<span class="typing-status-pill"><span>🎬</span><span id="video-progress-text">${statusText}</span><span class="typing-status-dots"><span class="dot"></span><span class="dot"></span><span class="dot"></span></span></span>`;
        clearAttachedReferenceImage();

        try {
            const presetSelect = document.getElementById("video-preset-select");
            const selectedPreset = presetSelect ? presetSelect.value : "fast";
            const isLtx = chosenModel.toLowerCase().includes("ltx");
            const payload = {
                model: chosenModel,
                prompt: videoPrompt || "A scenic waterfall cascading into a crystal lake at sunrise",
                resolution: selectedResolution,
                num_frames: numFrames,
                fps: isLtx ? 24 : 16,
                preset: selectedPreset,
                async_mode: true,
            };
            const initResp = await generateVideoApi(payload);
            const taskId = initResp.task_id;

            // Poll task status asynchronously to avoid browser socket timeouts
            let taskStatus = initResp;
            pauseAllSplatViewers();
            try {
                while (taskStatus.status === "processing" || taskStatus.status === "pending") {
                    await new Promise(r => setTimeout(r, 1500));
                    taskStatus = await getVideoTaskApi(taskId);
                    const progressTextEl = document.getElementById("video-progress-text");
                    if (progressTextEl && taskStatus.current_frame !== undefined) {
                        const pct = Math.round((taskStatus.progress || 0) * 100);
                        progressTextEl.textContent = `Synthesizing video: frame ${taskStatus.current_frame} / ${taskStatus.total_frames || totalLatent} (${pct}%)...`;
                    }
                }
            } finally {
                resumeAllSplatViewers();
            }

            if (taskStatus.status === "failed") {
                throw new Error(taskStatus.error || "Video synthesis failed on backend");
            }

            const item = taskStatus.data && taskStatus.data.length > 0 ? taskStatus.data[0] : {};
            const metrics = taskStatus.tpm_metrics || {};

            const summaryText = `Generated ${metrics.total_frames || numFrames} video frames (${metrics.resolution || '832x480'} @ 16 fps) in ${metrics.generation_time_s || 0}s (${metrics.fps_generated || 0} fps).`;
            contentDiv.innerHTML = `<div style="margin-bottom: 8px; font-size: 13.5px; color: var(--text-secondary);">${escapeHtml(summaryText)}</div>` + buildVideoCardHtml(item, metrics);
            metricsDiv.innerHTML = buildVideoMetricsHtml(metrics, taskStatus.model || chosenModel);
            metricsDiv.style.display = "flex";

            session.messages.push({
                role: "assistant",
                content: summaryText,
                isVideo: true,
                videoModel: taskStatus.model || chosenModel,
                videoItem: item,
                metrics: metrics,
                timestamp: Date.now()
            });
            saveSessionsState();
        } catch (err) {
            contentDiv.innerHTML = `<span style="color: var(--danger);">❌ Video Generation Error: ${escapeHtml(err.message)}</span>`;
        } finally {
            userInput.disabled = false;
            sendBtn.disabled = false;
            ensureInputPlaceholder();
            userInput.focus();
        }
        return;
    }
    if (routeTo3DEngine) {
        const threedPrompt = isExplicit3DCmd ? userText.slice(3).trim() : userText.trim();
        const qualitySelect = document.getElementById("threed-quality-select");
        const isPbr = qualitySelect ? (qualitySelect.value === "pbr") : false;
        const chosen3DModel = resolvePreferred3DModel();
        const isFlitoSelected = chosen3DModel.toLowerCase().includes("flito");
        const statusText = isFlitoSelected
            ? "Synthesizing 3D Gaussians & SDF mesh via Apple FLiTo (~15s)..."
            : (isPbr 
                ? "Synthesizing 3D mesh & multi-view PBR textures with MLX (~10m)..." 
                : "Synthesizing watertight 3D geometry with MLX (Fast Direct Bake)...");
        loaderDiv.innerHTML = `<span class="typing-status-pill"><span>🧊</span><span>${statusText}</span><span class="typing-status-dots"><span class="dot"></span><span class="dot"></span><span class="dot"></span></span></span>`;
        const refImg = currentRefUrl;
        clearAttachedReferenceImage();

        try {
            const paintResSelect = document.getElementById("threed-paint-res-select");
            const paintRes = paintResSelect ? parseInt(paintResSelect.value) : 512;
            const texResSelect = document.getElementById("threed-texture-res-select");
            const texRes = texResSelect ? parseInt(texResSelect.value) : 2048;

            const payload = {
                model: chosen3DModel,
                image: refImg || null,
                prompt: threedPrompt || (refImg ? null : "A futuristic cybernetic helmet"),
                steps: isFlitoSelected ? null : 30,
                guidance_scale: 5.0,
                octree_resolution: isFlitoSelected ? 64 : 256,
                target_face_count: 35000,
                auto_remove_bg: true,
                pbr_paint: isFlitoSelected ? false : isPbr,
                sdf_mesh: true,
                paint_resolution: paintRes || 512,
                texture_resolution: texRes || 2048,
                export_formats: isFlitoSelected ? ["glb", "ply", "spz", "usdz"] : ["glb", "usdz"],
            };
            const resp = await withSplatPause(() => generate3DApi(payload));
            const item = resp.data && resp.data.length > 0 ? resp.data[0] : {};

            const summaryText = isFlitoSelected
                ? `Generated FLiTo 3D asset (${(resp.tpm_metrics.gaussian_count || 0).toLocaleString()} Gaussians, ${(resp.tpm_metrics.faces || 0).toLocaleString()} mesh faces) in ${resp.tpm_metrics.generation_time_s}s.`
                : `Generated watertight 3D asset (${resp.tpm_metrics.faces.toLocaleString()} faces, ${resp.tpm_metrics.vertices.toLocaleString()} vertices) in ${resp.tpm_metrics.generation_time_s}s.`;
            contentDiv.innerHTML = `<div style="margin-bottom: 8px; font-size: 13.5px; color: var(--text-secondary);">${escapeHtml(summaryText)}</div>` + build3DCardHtml(item, resp.tpm_metrics);
            metricsDiv.innerHTML = build3DMetricsHtml(resp.tpm_metrics);
            metricsDiv.style.display = "flex";

            session.messages.push({
                role: "assistant",
                content: summaryText,
                is3D: true,
                model3DItem: item,
                metrics: resp.tpm_metrics,
                timestamp: Date.now()
            });
            saveSessionsState();
        } catch (err) {
            contentDiv.innerHTML = `<span style="color: var(--danger);">❌ 3D Generation Error: ${escapeHtml(err.message)}</span>`;
        } finally {
            userInput.disabled = false;
            sendBtn.disabled = false;
            ensureInputPlaceholder();
            userInput.focus();
        }
        return;
    }

    if (routeToImageEngine) {
        const isEdit = !!currentRefUrl || userText.startsWith("/edit");
        clearAttachedReferenceImage();

        let imagePrompt = userText.startsWith("/image") ? userText.slice(6).trim() : (userText.startsWith("/edit") ? userText.slice(5).trim() : userText.trim());
        if (!imagePrompt) imagePrompt = isEdit ? "Refine and enhance image details and lighting" : "A beautiful scenic view on Apple Silicon";

        const statusIcon = isEdit ? "✏️" : "🎨";
        const statusText = isEdit ? "Modifying image with Apple Silicon MLX..." : "Generating image with Apple Silicon MLX...";
        loaderDiv.innerHTML = `<span class="typing-status-pill"><span>${statusIcon}</span><span>${statusText}</span><span class="typing-status-dots"><span class="dot"></span><span class="dot"></span><span class="dot"></span></span></span>`;

        try {
            const recentContext = (session.messages || [])
                .slice(-6, -1)
                .map(m => `${m.role}: ${typeof m.content === 'string' ? m.content : JSON.stringify(m.content)}`)
                .join("\n");

            const resSelectEl = document.getElementById("image-resolution-select");
            const defaultRes = resSelectEl ? resSelectEl.value : "1024x1024";
            const finalResolution = extractResolution(imagePrompt, defaultRes);

            const isAutoExpand = autoExpandToggle ? autoExpandToggle.checked : false;
            const activeImg = (isImageModelName(activeModel) ? activeModel : null) || activeImageModel;
            const stepsSliderEl = document.getElementById("image-steps-slider");
            let selectedSteps = stepsSliderEl ? parseInt(stepsSliderEl.value) : 4;
            if (!stepsSliderEl && activeImg) {
                const lowerImg = activeImg.toLowerCase();
                if ((lowerImg.includes("qwen") && lowerImg.includes("image")) || lowerImg.includes("studio-image")) {
                    selectedSteps = lowerImg.includes("turbo") ? 8 : 40;
                }
            }
            const imgPayload = {
                prompt: imagePrompt,
                size: finalResolution,
                steps: selectedSteps || 4,
                auto_expand: isAutoExpand,
                context: isAutoExpand ? recentContext : null,
                response_format: "url"
            };
            if (activeImg) imgPayload.model = activeImg;
            if (isEdit && currentRefUrl) {
                imgPayload.image = currentRefUrl;
                imgPayload.guidance = 2.5;
            }

            const imgData = await withSplatPause(() => generateImageApi(imgPayload, isEdit));
            const item = imgData.data[0];
            const metrics = imgData.tpm_metrics || {};

            const checkModel = (metrics.model || activeModel || "").toLowerCase();
            const supportsEdit = metrics.supports_editing !== undefined 
                ? metrics.supports_editing 
                : (checkModel.includes("flux") || (checkModel.includes("qwen") && checkModel.includes("image")) || checkModel.includes("studio-image"));
            const modelDisplayName = (metrics.model || activeModel || "").split("/").pop();

            contentDiv.innerHTML = buildImageCardHtml({
                url: item.url,
                imagePrompt: imagePrompt,
                revisedPrompt: item.revised_prompt || "",
                supportsEdit: supportsEdit
            });

            metricsDiv.innerHTML = buildImageMetricsHtml(metrics, modelDisplayName);
            metricsDiv.style.display = "flex";
            chatContainer.scrollTop = chatContainer.scrollHeight;

            session.messages.push({
                role: "assistant",
                isImageGen: true,
                imageUrl: item.url,
                imagePrompt: imagePrompt,
                revisedPrompt: item.revised_prompt || "",
                supportsEdit: supportsEdit,
                modelDisplayName: modelDisplayName,
                metrics: metrics,
                timestamp: Date.now()
            });
            session.updatedAt = Date.now();
            saveSessionsState();
            renderSessionsList();

        } catch (err) {
            console.error("Image Generation Error:", err);
            contentDiv.innerHTML = "";
            const errSpan = document.createElement("span");
            errSpan.style.color = "#ef4444";
            errSpan.textContent = `Error generating image: ${err.message}`;
            contentDiv.appendChild(errSpan);
        } finally {
            userInput.disabled = false;
            sendBtn.disabled = false;
            ensureInputPlaceholder();
            if (!isMobileView()) userInput.focus();
        }
        return;
    }

    // Text completion via SSE streaming
    const rollingMessages = (session.messages || [])
        .filter(m => !m.isImageGen)
        .slice(-10)
        .map(m => ({ role: m.role, content: m.content }));

    const payload = {
        model: activeModel,
        messages: rollingMessages,
        max_tokens: parseInt(tokensInput.value) || 4096,
        temperature: parseFloat(tempSlider.value),
        stream: true,
        reasoning: reasoningCheckbox.checked
    };

    let metricsRendered = false;

    try {
        contentDiv.innerHTML = ""; // Clear loader
        const result = await streamChatCompletion(
            payload,
            (accumulatedText) => {
                contentDiv.innerHTML = formatMessageHtml(accumulatedText);
                chatContainer.scrollTop = chatContainer.scrollHeight;
            },
            (metrics, usage) => {
                if (!metricsRendered) {
                    metricsRendered = true;
                    metricsDiv.innerHTML = buildChatMetricsHtml(metrics, usage);
                    metricsDiv.style.display = "flex";
                    chatContainer.scrollTop = chatContainer.scrollHeight;
                }
            }
        );

        session.messages.push({
            role: "assistant",
            content: result.text,
            metrics: result.metrics,
            usage: result.usage,
            timestamp: Date.now()
        });
        session.updatedAt = Date.now();
        saveSessionsState();
        renderSessionsList();

    } catch (err) {
        console.error("Inference Error:", err);
        contentDiv.innerHTML = "";
        const errSpan = document.createElement("span");
        errSpan.style.color = "#ef4444";
        errSpan.textContent = `Error: ${err.message}`;
        contentDiv.appendChild(errSpan);
    } finally {
        userInput.disabled = false;
        sendBtn.disabled = false;
        ensureInputPlaceholder();
        if (!isMobileView()) userInput.focus();
    }
}

/**
 * Expose global window attributes for HTML string event handlers
 */
function registerWindowHandlers() {
    window.openImageLightbox = openImageLightbox;
    window.closeImageLightbox = closeImageLightbox;
    window.copyImageLink = copyImageLink;
    window.handleUnsupportedModify = handleUnsupportedModify;
    window.toggleThought = toggleThought;
    window.switchSession = switchSession;
    window.deleteSession = deleteSession;
    window.attachReferenceImage = attachReferenceImage;
    window.clearAttachedReferenceImage = clearAttachedReferenceImage;
}

/**
 * Initialize event listeners across playground DOM
 */
function initEventListeners() {
    // Theme & Lightbox
    initTheme();
    initLightbox();
    registerWindowHandlers();

    // Sidebar navigation
    if (sidebarToggleBtn) sidebarToggleBtn.addEventListener("click", toggleSidebar);
    if (sidebarCloseBtn) sidebarCloseBtn.addEventListener("click", closeSidebar);
    if (sidebarBackdrop) sidebarBackdrop.addEventListener("click", closeSidebar);

    window.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && isMobileView() && document.body.classList.contains("sidebar-open")) {
            closeSidebar();
        }
    });

    window.addEventListener("resize", () => {
        if (!isMobileView()) {
            document.body.classList.remove("sidebar-open");
        } else {
            document.body.classList.remove("sidebar-collapsed");
        }
        if (activeModel) {
            updateHeaderBadge(activeModel, activeDraftModel, window._lastSpecMode, window._lastHasMtp, window._lastDraftTokens, window._lastBackend);
        }
    });

    try {
        if (!isMobileView() && localStorage.getItem("tpm_mlx_sidebar_collapsed") === "true") {
            document.body.classList.add("sidebar-collapsed");
        }
    } catch(e) {}

    // Model selection dropdowns & custom inputs
    modelSelect.addEventListener("change", () => {
        if (modelSelect.value === "__CUSTOM__") {
            customModelGroup.style.display = "flex";
        } else {
            customModelGroup.style.display = "none";
        }
        handleModelSelectionChange();
    });

    if (customModelInput) {
        customModelInput.addEventListener("input", () => {
            handleModelSelectionChange();
        });
    }

    draftSelect.addEventListener("change", () => {
        if (draftSelect.value === "__CUSTOM__") {
            customDraftGroup.style.display = "flex";
        } else {
            customDraftGroup.style.display = "none";
        }
    });

    tempSlider.addEventListener("input", (e) => {
        tempVal.textContent = parseFloat(e.target.value).toFixed(1);
    });

    const imageStepsSlider = document.getElementById("image-steps-slider");
    const imageStepsVal = document.getElementById("image-steps-val");
    if (imageStepsSlider && imageStepsVal) {
        imageStepsSlider.addEventListener("input", (e) => {
            imageStepsVal.textContent = e.target.value;
        });
    }

    if (autoExpandToggle && directorDesc) {
        autoExpandToggle.addEventListener("change", () => {
            if (autoExpandToggle.checked) {
                directorDesc.innerHTML = 'Enriches short prompts with cinematography details. Toggle OFF for <b>Direct Mode</b> (minimal VRAM & max speed).';
                directorDesc.style.color = 'var(--text-secondary)';
            } else {
                directorDesc.innerHTML = '⚡ <b>Direct Mode (Minimal VRAM)</b>: Text LLM bypassed. Generates directly from raw prompt for lowest memory.';
                directorDesc.style.color = '#38bdf8';
            }
        });
    }

    if (uploadBtn && imageUploadInput) {
        uploadBtn.addEventListener("click", () => imageUploadInput.click());
        imageUploadInput.addEventListener("change", async (e) => {
            const file = e.target.files[0];
            if (!file) return;

            uploadBtn.disabled = true;
            try {
                const data = await uploadImageApi(file);
                attachReferenceImage(data.url, file.name);
            } catch (err) {
                alert("Image upload failed: " + err.message);
            } finally {
                uploadBtn.disabled = false;
                imageUploadInput.value = "";
            }
        });
    }

    loadModelBtn.addEventListener("click", handleLoadModel);
    if (unloadModelBtn) {
        unloadModelBtn.addEventListener("click", handleUnloadModels);
    }

    reasoningCheckbox.addEventListener("change", updateReasoningBadge);
    reasoningContainer.addEventListener("click", (e) => {
        if (e.target.closest(".switch")) return;
        reasoningCheckbox.checked = !reasoningCheckbox.checked;
        reasoningCheckbox.dispatchEvent(new Event("change"));
    });
    updateReasoningBadge();

    if (directorModeToggle) {
        directorModeToggle.addEventListener("change", () => {
            const isDir = directorModeToggle.checked;
            if (directorStateBadge) {
                directorStateBadge.textContent = isDir ? "ON" : "OFF";
                directorStateBadge.style.color = isDir ? "var(--primary)" : "var(--text-primary)";
                directorStateBadge.style.borderColor = isDir ? "var(--primary)" : "var(--border-hover)";
            }
            if (directorCinematographyGroup) {
                directorCinematographyGroup.style.display = isDir ? "block" : "none";
            }
        });
    }

    if (directorPlanBtn) {
        directorPlanBtn.addEventListener("click", () => {
            const cur = (userInput && userInput.value ? userInput.value.trim() : "");
            const clean = cur.replace(/^\/(?:video|animate|director|scene|remix|plan|storyboard)\s*/i, "").trim();
            if (userInput) {
                userInput.value = `/plan ${clean || "A cinematic shot at golden hour"}`;
                sendMessage();
            }
        });
    }

    if (directorStoryboardBtn) {
        directorStoryboardBtn.addEventListener("click", () => {
            const cur = (userInput && userInput.value ? userInput.value.trim() : "");
            const clean = cur.replace(/^\/(?:video|animate|director|scene|remix|plan|storyboard)\s*/i, "").trim();
            if (userInput) {
                userInput.value = `/storyboard ${clean || "A lantern drifting down a misty river at dusk"}`;
                sendMessage();
            }
        });
    }

    // Auto-growing textarea
    userInput.addEventListener("input", () => {
        userInput.style.height = "auto";
        userInput.style.height = Math.min(userInput.scrollHeight, 140) + "px";
    });

    userInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });
    sendBtn.addEventListener("click", sendMessage);

    // Session actions
    if (newChatBtn) newChatBtn.addEventListener("click", () => {
        createNewSession(activeModel, true);
        ensureInputPlaceholder();
    });
    if (headerNewChatBtn) headerNewChatBtn.addEventListener("click", () => {
        createNewSession(activeModel, true);
        ensureInputPlaceholder();
    });
    if (exportChatBtn) exportChatBtn.addEventListener("click", exportCurrentChat);
    if (clearSessionsBtn) clearSessionsBtn.addEventListener("click", () => {
        clearAllSessions();
        ensureInputPlaceholder();
    });

    // Global Cmd+K / Ctrl+K shortcut for New Chat
    window.addEventListener("keydown", (e) => {
        if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
            e.preventDefault();
            createNewSession(activeModel, true);
            ensureInputPlaceholder();
        }
    });

    // Session Switch / Render callback registration
    registerSessionCallbacks({
        onSwitch: (sessionId, isCurrent) => {
            renderSessionMessages(sessionId);
            ensureInputPlaceholder();
            if (isMobileView()) closeSidebar();
            if (userInput && !isMobileView()) userInput.focus();
        },
        onRender: () => {
            renderSessionsList();
        }
    });
}

// Bootstrap on DOM ready
document.addEventListener("DOMContentLoaded", () => {
    initEventListeners();
    loadSessionsState(activeModel);
    fetchModels();
});
