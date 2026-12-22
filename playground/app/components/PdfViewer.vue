<template>
  <div class="flex h-full min-h-0 flex-col">
    <!-- Equal side columns keep the page box centred; a fixed third could not fit the zoom group. -->
    <div class="grid grid-cols-[1fr_auto_1fr] items-center gap-2 border-b border-default px-3 py-2">
      <div />
      <div class="flex items-center gap-1">
        <UInput
          v-model.number="pageDraft"
          type="number"
          size="sm"
          class="w-16"
          aria-label="Page number"
          :min="1"
          :max="pageCount || 1"
          :disabled="status !== 'ready'"
          @keydown.enter="goToPage(pageDraft)"
          @blur="goToPage(pageDraft)"
        />
        <span class="text-sm text-muted">/ {{ pageCount || "–" }}</span>
      </div>
      <div class="flex items-center justify-self-end gap-1">
        <UButton
          icon="i-lucide-zoom-out"
          color="neutral"
          variant="ghost"
          aria-label="Zoom out"
          :disabled="zoom <= MIN_ZOOM"
          @click="setZoom(zoom - ZOOM_STEP)"
        />
        <span class="w-12 text-center text-sm tabular-nums">{{ zoomLabel }}</span>
        <UButton
          icon="i-lucide-zoom-in"
          color="neutral"
          variant="ghost"
          aria-label="Zoom in"
          :disabled="zoom >= MAX_ZOOM"
          @click="setZoom(zoom + ZOOM_STEP)"
        />
        <UButton
          label="Reset"
          size="sm"
          color="neutral"
          variant="ghost"
          :disabled="zoom === 1"
          @click="setZoom(1)"
        />
      </div>
    </div>

    <!-- Only the inner box scrolls, so the page arrows stay put over the canvas. -->
    <div class="relative min-h-0 flex-1">
      <div class="h-full overflow-auto bg-elevated/50 p-4">
        <!-- v-show, not v-if: the canvas must exist before the first render. -->
        <canvas v-show="status === 'ready'" ref="canvas" class="mx-auto block shadow-md" />
      </div>
      <template v-if="status === 'ready'">
        <button
          type="button"
          :class="['left-3', ARROW_BUTTON_CLASS]"
          aria-label="Previous page"
          :disabled="!canGoPrevious"
          @click="goToPage(page - 1)"
        >
          <UIcon name="i-lucide-chevron-left" class="size-6" />
        </button>
        <button
          type="button"
          :class="['right-3', ARROW_BUTTON_CLASS]"
          aria-label="Next page"
          :disabled="!canGoNext"
          @click="goToPage(page + 1)"
        >
          <UIcon name="i-lucide-chevron-right" class="size-6" />
        </button>
      </template>
      <div
        v-if="status !== 'ready'"
        class="absolute inset-0 flex flex-col items-center justify-center gap-2 text-sm text-muted"
      >
        <UIcon
          :name="STATUS_ICONS[status]"
          class="size-8"
          :class="{ 'animate-spin': status === 'loading' }"
        />
        <p>{{ STATUS_MESSAGES[status] }}</p>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import type { PDFDocumentLoadingTask, PDFDocumentProxy, RenderTask } from "pdfjs-dist";
import { computed, onBeforeUnmount, onMounted, ref, useTemplateRef, watch } from "vue";

type ViewerStatus = "empty" | "loading" | "ready" | "error";

/** pdfjs parses PDFs in a web worker; Vite emits this file as an asset and rewrites the URL. */
const WORKER_SRC = new URL("pdfjs-dist/build/pdf.worker.min.mjs", import.meta.url).toString();
const MIN_ZOOM = 0.5;
const MAX_ZOOM = 3;
const ZOOM_STEP = 0.25;
/** The on-canvas page arrows: native buttons, so this dark translucent look needs no overrides. */
const ARROW_BUTTON_CLASS = [
  "absolute top-1/2 flex size-10 -translate-y-1/2 items-center justify-center rounded-full",
  "bg-black/45 text-white shadow-md backdrop-blur-sm transition-colors hover:bg-black/70",
  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary",
  "disabled:cursor-not-allowed disabled:opacity-30 disabled:hover:bg-black/45",
].join(" ");
const STATUS_ICONS: Record<Exclude<ViewerStatus, "ready">, string> = {
  empty: "i-lucide-file-text",
  loading: "i-lucide-loader-circle",
  error: "i-lucide-file-warning",
};
const STATUS_MESSAGES: Record<Exclude<ViewerStatus, "ready">, string> = {
  empty: "Select or upload a PDF to view it.",
  loading: "Loading PDF…",
  error: "Could not load this PDF.",
};

const props = defineProps<{
  /** URL of the PDF to show (`GET /documents/{id}/file`), or null for the empty state. */
  fileUrl: string | null;
}>();
/** 1-based page shown; the parent sets it to jump, e.g. to a citation. */
const page = defineModel<number>("page", { required: true });

/*
 * pdfjs objects stay in plain variables: Vue's reactive proxies break their private fields.
 * Destroying the loading task also destroys the document it loaded.
 */
let loadingTask: PDFDocumentLoadingTask | null = null;
let pdfDocument: PDFDocumentProxy | null = null;
let renderTask: RenderTask | null = null;
/** Bumped by every load or render, so a slower, older one can tell it was superseded. */
let loadToken = 0;
let renderToken = 0;

const canvas = useTemplateRef<HTMLCanvasElement>("canvas");
const status = ref<ViewerStatus>("empty");
const pageCount = ref(0);
const zoom = ref(1);
/** Text in the page-number box; applied on Enter or blur. */
const pageDraft = ref(page.value);

const canGoPrevious = computed(() => status.value === "ready" && page.value > 1);
const canGoNext = computed(() => status.value === "ready" && page.value < pageCount.value);
const zoomLabel = computed(() => `${Math.round(zoom.value * 100)}%`);

onMounted(() => loadDocument(props.fileUrl));
onBeforeUnmount(releaseDocument);
// Registered before the page watcher on purpose: when a citation switches the document and the
// page together, the old document is released first, so the page change is not rendered on it.
watch(() => props.fileUrl, loadDocument);
watch([page, zoom], onPageOrZoomChange);
watch(page, (value) => (pageDraft.value = value));

async function loadDocument(url: string | null): Promise<void> {
  const token = ++loadToken;
  releaseDocument();
  pageCount.value = 0;
  if (url === null) {
    status.value = "empty";
    return;
  }
  status.value = "loading";
  try {
    const pdfjs = await import("pdfjs-dist");
    pdfjs.GlobalWorkerOptions.workerSrc = WORKER_SRC;
    if (token !== loadToken) {
      return;
    }
    loadingTask = pdfjs.getDocument({ url });
    const loaded = await loadingTask.promise;
    if (token !== loadToken) {
      return;
    }
    pdfDocument = loaded;
    pageCount.value = loaded.numPages;
    status.value = "ready";
    page.value = clampPage(page.value);
    await renderPage();
  } catch {
    // A superseded load rejects when its task is destroyed; only the current one reports.
    if (token === loadToken) {
      status.value = "error";
    }
  }
}

function releaseDocument(): void {
  cancelRender();
  void loadingTask?.destroy();
  loadingTask = null;
  pdfDocument = null;
}

function clampPage(value: number): number {
  return Math.min(Math.max(Math.trunc(value) || 1, 1), Math.max(pageCount.value, 1));
}

async function renderPage(): Promise<void> {
  const loaded = pdfDocument;
  const target = canvas.value;
  if (loaded === null || target === null) {
    return;
  }
  const token = ++renderToken;
  cancelRender();
  try {
    const pdfPage = await loaded.getPage(page.value);
    if (token !== renderToken) {
      return;
    }
    const viewport = pdfPage.getViewport({ scale: zoom.value });
    // Draw at device resolution and scale down with CSS, so text stays sharp on HiDPI screens.
    const outputScale = window.devicePixelRatio || 1;
    target.width = Math.floor(viewport.width * outputScale);
    target.height = Math.floor(viewport.height * outputScale);
    target.style.width = `${Math.floor(viewport.width)}px`;
    target.style.height = `${Math.floor(viewport.height)}px`;
    const task = pdfPage.render({
      canvas: target,
      viewport,
      transform: outputScale === 1 ? undefined : [outputScale, 0, 0, outputScale, 0, 0],
    });
    renderTask = task;
    await task.promise;
    if (renderTask === task) {
      renderTask = null;
    }
  } catch (caught) {
    // Cancelling a render rejects its promise on purpose; that is not a failure.
    if (token === renderToken && !isRenderingCancelled(caught)) {
      status.value = "error";
    }
  }
}

function cancelRender(): void {
  renderTask?.cancel();
  renderTask = null;
}

function isRenderingCancelled(caught: unknown): boolean {
  return caught instanceof Error && caught.name === "RenderingCancelledException";
}

function onPageOrZoomChange(): void {
  if (status.value !== "ready") {
    return;
  }
  const clamped = clampPage(page.value);
  if (clamped !== page.value) {
    // Re-triggers this watcher with a valid page, which then renders.
    page.value = clamped;
    return;
  }
  void renderPage();
}

function goToPage(value: number): void {
  page.value = clampPage(value);
  // Reset the box even when the page did not change, e.g. after typing an out-of-range number.
  pageDraft.value = page.value;
}

function setZoom(value: number): void {
  zoom.value = Math.min(Math.max(value, MIN_ZOOM), MAX_ZOOM);
}
</script>
