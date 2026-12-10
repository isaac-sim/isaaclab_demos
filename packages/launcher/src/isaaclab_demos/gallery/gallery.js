// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
"use strict";

const byId = (id) => document.getElementById(id);

function element(name, className, text) {
  const node = document.createElement(name);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function tagChips(tags) {
  return tags.map((tag) => element("span", "tag", tag));
}

function renderMedia(demo) {
  const stage = byId("preview-media");
  const previous = stage.querySelector("video");
  if (previous) previous.pause();
  stage.replaceChildren();

  function showFallback(message) {
    stage.replaceChildren();
    if (demo.poster) {
      const poster = element("img");
      poster.alt = "";
      poster.addEventListener("error", () => poster.remove(), { once: true });
      poster.src = demo.poster;
      stage.append(poster);
    }
    stage.append(element("span", "media-message", message));
  }

  if (!demo.video) {
    showFallback("No recording available");
    return;
  }
  const video = element("video");
  video.controls = true;
  video.playsInline = true;
  video.preload = "metadata";
  video.setAttribute("aria-label", demo.title + " recording");
  if (demo.poster) video.poster = demo.poster;
  video.addEventListener("error", () => {
    if (video.isConnected) showFallback("Recording could not be loaded");
  }, { once: true });
  stage.append(video);
  video.src = demo.video;
}

function showDemo(demo) {
  renderMedia(demo);
  byId("preview-title").textContent = demo.title;
  byId("preview-description").textContent = demo.description;
  byId("preview-tags").replaceChildren(...tagChips(demo.tags));
  const commit = byId("lab-commit");
  commit.href = "https://github.com/isaac-sim/IsaacLab/commit/" + demo.isaaclab_commit;
  commit.title = demo.isaaclab_commit;
  commit.firstElementChild.textContent = demo.isaaclab_commit.slice(0, 8);
  // Keep flags together when wrapping a long command on a narrow screen.
  byId("launch-command").replaceChildren(...demo.command.split(/( +)/).map((token) =>
    token.trim() ? element("span", "command-token", token) : document.createTextNode(token)
  ));
  byId("copy-command").textContent = "Copy command";
  byId("copy-status").textContent = "";
}

async function copyCommand() {
  const code = byId("launch-command");
  const command = code.textContent;
  try {
    await navigator.clipboard.writeText(command);
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(code);
    selection.removeAllRanges();
    selection.addRange(range);
    if (!document.execCommand("copy")) {
      byId("copy-status").textContent = "Command selected. Use your system copy shortcut.";
      return;
    }
    selection.removeAllRanges();
  }
  if (code.textContent === command) {
    byId("copy-command").textContent = "Copied";
    byId("copy-status").textContent = "Command copied.";
  }
}

function makeCard(demo) {
  const card = element("button", "demo-card");
  card.type = "button";
  card.setAttribute("aria-label", "Preview " + demo.title);
  const image = element("span", "card-image");
  if (demo.poster) {
    const poster = element("img");
    poster.alt = "";
    poster.loading = "lazy";
    poster.addEventListener("error", () => { image.textContent = "Preview unavailable"; }, { once: true });
    poster.src = demo.poster;
    image.append(poster);
  } else {
    image.textContent = "Preview unavailable";
  }
  const body = element("span", "card-body");
  const tags = element("span", "tags");
  tags.append(...tagChips(demo.tags));
  body.append(element("span", "card-title", demo.title), tags);
  card.append(image, body);
  return card;
}

function initGallery(demos) {
  const allTags = [...new Set(demos.flatMap((demo) => demo.tags))].sort();
  const activeTags = new Set();
  const filters = new Map();
  const cards = new Map();
  const spotlight = byId("spotlight");
  let selected;

  function select(demo, updateUrl = true) {
    if (selected !== demo) {
      if (selected) cards.get(selected).setAttribute("aria-pressed", "false");
      selected = demo;
      showDemo(demo);
      cards.get(demo).setAttribute("aria-pressed", "true");
      if (updateUrl) {
        const url = new URL(window.location.href);
        // A file URL can change its fragment without navigating to another document.
        if (url.protocol === "file:") url.hash = new URLSearchParams({ demo: demo.id });
        else url.searchParams.set("demo", demo.id);
        history.replaceState(null, "", url);
      }
    }
    spotlight.hidden = false;
  }

  function filter() {
    const words = byId("search").value.toLowerCase().trim().split(/\s+/);
    const matches = demos.filter((demo) => {
      const contents = [demo.title, demo.id, demo.description, ...demo.tags].join(" ").toLowerCase();
      return words.every((word) => contents.includes(word)) && [...activeTags].every((tag) => demo.tags.includes(tag));
    });
    filters.forEach((button, tag) => {
      button.setAttribute("aria-pressed", tag ? activeTags.has(tag) : activeTags.size === 0);
    });
    const matching = new Set(matches);
    cards.forEach((button, demo) => { button.hidden = !matching.has(demo); });
    if (matches.length) {
      if (!matching.has(selected)) select(matches[0]);
      else spotlight.hidden = false;
    } else {
      byId("preview-media").querySelector("video")?.pause();
      spotlight.hidden = true;
    }
    byId("count").textContent = String(matches.length);
    byId("status").textContent = matches.length + (matches.length === 1 ? " demo found." : " demos found.");
    byId("empty-state").hidden = matches.length > 0;
  }

  for (const tag of ["", ...allTags]) {
    const button = element("button", "filter", tag || "All tags");
    button.type = "button";
    button.addEventListener("click", () => {
      if (!tag) activeTags.clear();
      else if (activeTags.has(tag)) activeTags.delete(tag);
      else activeTags.add(tag);
      filter();
    });
    byId("filters").append(button);
    filters.set(tag, button);
  }

  for (const demo of demos) {
    const card = makeCard(demo);
    cards.set(demo, card);
    card.setAttribute("aria-pressed", "false");
    card.addEventListener("click", () => {
      select(demo);
      byId("preview-title").focus({ preventScroll: true });
      spotlight.scrollIntoView({ block: "start" });
    });
    byId("cards").append(card);
  }

  byId("search").addEventListener("input", filter);
  byId("clear-filters").addEventListener("click", () => {
    byId("search").value = "";
    activeTags.clear();
    filter();
    byId("search").focus();
  });
  byId("copy-command").addEventListener("click", copyCommand);
  const queryId = new URLSearchParams(window.location.search).get("demo");
  const fileId = new URLSearchParams(window.location.hash.slice(1)).get("demo");
  const demoId = window.location.protocol === "file:" ? fileId || queryId : queryId;
  select(demos.find((demo) => demo.id === demoId) || demos[0], false);
  filter();
  byId("load-message").hidden = true;
  byId("library").hidden = false;
}

try {
  const demos = JSON.parse(byId("demo-catalog").textContent);
  if (demos.length) initGallery(demos);
  else byId("load-message").textContent = "No demos available.";
} catch {
  byId("load-message").textContent = "The demo catalog could not be loaded.";
}
