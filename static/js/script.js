/* Destinex AI — Interactive Discovery, Sliding Feature Cards, Navigation Dropdown, Maps & Auth Helpers */

document.addEventListener("DOMContentLoaded", () => {
  initHeaderScrollState();
  initScrollProgress();
  initMobileNav();
  initProfileMenu();
  const helpBtn = document.getElementById("help");
  const guideDlg = document.getElementById("guide");
  if (helpBtn && guideDlg) {
    helpBtn.onclick = () => guideDlg.showModal();
  }
  initFeatureSlider();
  initDropzone();
  initLocationToggle();
  initDirectoryControls();
  initDietFilters();
  initTabs();
  initChartSwitchers();
  initLeafletMap();
  initQrModal();
  initSpotlightCards();
  initScrollReveals();
  initCountUps();
  initImageFallbacks();
  initPasswordToggles();
});

function initHeaderScrollState() {
  const header = document.querySelector(".site-header");
  if (!header) return;
  const sync = () => {
    const scrolled = window.scrollY > 40;
    header.classList.toggle("scrolled", scrolled);
    const activeScene = document.querySelector(".travel-hero .scene.current");
    if (activeScene && window.scrollY < window.innerHeight && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      activeScene.style.transform = `scale(1.03) translateY(${(window.scrollY * 0.14).toFixed(1)}px)`;
    } else if (activeScene) {
      activeScene.style.transform = "";
    }
  };
  sync();
  window.addEventListener("scroll", sync, { passive: true });
}

function initScrollProgress() {
  const bar = document.getElementById("scrollProgress");
  if (!bar) return;
  let ticking = false;
  const update = () => {
    const doc = document.documentElement;
    const max = Math.max(1, doc.scrollHeight - window.innerHeight);
    const ratio = Math.min(1, Math.max(0, window.scrollY / max));
    bar.style.transform = `scaleX(${ratio.toFixed(4)})`;
    ticking = false;
  };
  window.addEventListener(
    "scroll",
    () => {
      if (!ticking) {
        requestAnimationFrame(update);
        ticking = true;
      }
    },
    { passive: true },
  );
  update();
}

function initProfileMenu() {
  const btn = document.getElementById("profileMenuBtn");
  const menu = document.getElementById("profileDropdown");
  if (!btn || !menu) return;
  const close = () => {
    menu.hidden = true;
    btn.setAttribute("aria-expanded", "false");
  };
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    const opening = menu.hidden;
    menu.hidden = !opening;
    btn.setAttribute("aria-expanded", String(opening));
  });
  document.addEventListener("click", (e) => {
    if (!menu.hidden && !menu.contains(e.target) && e.target !== btn) close();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !menu.hidden) {
      close();
      btn.focus();
    }
  });
}

function initFeatureSlider() {
  const track = document.getElementById("featureSliderTrack");
  const prev = document.getElementById("slidePrev");
  const next = document.getElementById("slideNext");
  const dotsWrap = document.getElementById("slideDots");
  if (!track) return;

  const cards = [...track.querySelectorAll(".slide-card")];
  if (!cards.length) return;
  const dots = dotsWrap ? [...dotsWrap.querySelectorAll(".slider-dot")] : [];
  let current = 0;
  let paused = false;
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const stepSize = () => {
    const first = cards[0];
    return first ? first.getBoundingClientRect().width + 16 : 310;
  };

  const updateDots = (idx) => {
    current = Math.max(0, Math.min(cards.length - 1, idx));
    dots.forEach((d, i) => d.setAttribute("aria-pressed", String(i === current)));
  };

  const goTo = (idx) => {
    const wrapped = (idx + cards.length) % cards.length;
    track.scrollTo({ left: wrapped * stepSize(), behavior: reduced ? "auto" : "smooth" });
    updateDots(wrapped);
  };

  prev?.addEventListener("click", () => goTo(current - 1));
  next?.addEventListener("click", () => goTo(current + 1));
  dots.forEach((dot, i) => dot.addEventListener("click", () => goTo(i)));

  // Drag-to-scroll on desktop mouse pointer
  let isDown = false;
  let startX = 0;
  let scrollLeftStart = 0;
  track.addEventListener("pointerdown", (e) => {
    if (e.pointerType !== "mouse") return;
    isDown = true;
    paused = true;
    startX = e.pageX;
    scrollLeftStart = track.scrollLeft;
  });
  window.addEventListener("pointermove", (e) => {
    if (!isDown) return;
    const dx = e.pageX - startX;
    track.scrollLeft = scrollLeftStart - dx;
  });
  window.addEventListener("pointerup", () => {
    if (!isDown) return;
    isDown = false;
    paused = false;
  });

  track.addEventListener("scroll", () => {
    const idx = Math.round(track.scrollLeft / Math.max(1, stepSize()));
    updateDots(idx);
  }, { passive: true });

  ["mouseenter", "focusin", "touchstart"].forEach((ev) =>
    track.addEventListener(ev, () => { paused = true; }, { passive: true }),
  );
  ["mouseleave", "focusout", "touchend"].forEach((ev) =>
    track.addEventListener(ev, () => { paused = false; }, { passive: true }),
  );

  if (!reduced) {
    setInterval(() => {
      if (!paused && document.visibilityState === "visible") {
        goTo(current + 1);
      }
    }, 5200);
  }
}

function initPasswordToggles() {
  document.querySelectorAll("[data-toggle-pw]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.getAttribute("data-toggle-pw");
      const input = document.getElementById(targetId);
      if (!input) return;
      const show = input.type === "password";
      input.type = show ? "text" : "password";
      btn.textContent = show ? "Hide" : "Show";
      btn.setAttribute("aria-pressed", String(show));
    });
  });
  const loginForm = document.getElementById("unifiedLoginForm");
  if (loginForm) {
    const submitBtn = loginForm.querySelector('[type="submit"]');
    loginForm.addEventListener("submit", () => {
      if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.textContent = "Signing in…";
      }
    });
    window.addEventListener("pageshow", () => {
      if (submitBtn) {
        submitBtn.disabled = false;
        submitBtn.textContent = "Sign In";
      }
    });
  }
}

function initSpotlightCards() {
  if (!window.matchMedia("(hover: hover)").matches) return;
  document.querySelectorAll("[data-spotlight]").forEach((card) => {
    card.addEventListener("pointermove", (e) => {
      const rect = card.getBoundingClientRect();
      const x = ((e.clientX - rect.left) / Math.max(1, rect.width)) * 100;
      const y = ((e.clientY - rect.top) / Math.max(1, rect.height)) * 100;
      card.style.setProperty("--mx", `${x.toFixed(1)}%`);
      card.style.setProperty("--my", `${y.toFixed(1)}%`);
    });
  });
}

function initScrollReveals() {
  const items = [...document.querySelectorAll(".reveal-on-scroll")];
  if (!items.length) return;
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduced || typeof IntersectionObserver === "undefined") {
    items.forEach((el) => el.classList.add("is-visible"));
    return;
  }
  const io = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting || entry.boundingClientRect.top <= window.innerHeight + 160) {
          entry.target.classList.add("is-visible");
          io.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.01, rootMargin: "180px 0px 180px 0px" },
  );
  const checkAboveOrNearFold = () => {
    const cutoff = window.innerHeight + 220;
    items.forEach((el) => {
      if (!el.classList.contains("is-visible") && el.getBoundingClientRect().top <= cutoff) {
        el.style.transitionDelay = "0ms";
        el.classList.add("is-visible");
        io.unobserve(el);
      }
    });
  };
  items.forEach((el, idx) => {
    el.style.setProperty("--reveal-delay", `${Math.min((idx % 4) * 40, 120)}ms`);
    io.observe(el);
  });
  checkAboveOrNearFold();
  window.addEventListener("scroll", checkAboveOrNearFold, { passive: true });
}

function initImageFallbacks() {
  document.addEventListener(
    "error",
    (e) => {
      const img = e.target;
      if (!(img instanceof HTMLImageElement) || !img.classList.contains("card-img")) return;
      const wrap = img.closest(".card-img-wrap");
      if (!wrap || wrap.querySelector(".img-placeholder")) return;
      img.hidden = true;
      const box = document.createElement("div");
      box.className = "img-placeholder";
      box.textContent = img.alt ? `${img.alt} — photo unavailable` : "Photo unavailable";
      wrap.appendChild(box);
    },
    true,
  );
}

function initCountUps() {
  const els = [...document.querySelectorAll("[data-countup]")];
  if (!els.length) return;
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  els.forEach((el) => {
    const target = Number(el.dataset.countup);
    if (!Number.isFinite(target)) return;
    const suffix = el.dataset.suffix || "";
    if (reduced || target === 0) {
      el.textContent = `${target}${suffix}`;
      return;
    }
    const start = performance.now();
    const dur = 580;
    const tick = (now) => {
      const p = Math.min(1, (now - start) / dur);
      const eased = 1 - Math.pow(1 - p, 3);
      el.textContent = `${Math.round(target * eased)}${suffix}`;
      if (p < 1) requestAnimationFrame(tick);
      else el.textContent = `${target}${suffix}`;
    };
    requestAnimationFrame(tick);
  });
}

function initMobileNav() {
  const btn = document.getElementById("mobileMenuBtn");
  const links = document.getElementById("navLinks");
  const header = document.querySelector(".site-header");
  if (!btn || !links) return;
  const menu = (open) => {
    links.classList.toggle("open", open);
    header?.classList.toggle("menu-open", open);
    btn.setAttribute("aria-expanded", open);
  };
  btn.onclick = () => menu(!links.classList.contains("open"));
  links.addEventListener("click", (e) => {
    if (!e.target.closest("#profileMenuBtn")) menu(false);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && links.classList.contains("open")) {
      menu(false);
      btn.focus();
    }
  });
  document
    .getElementById("quick")
    ?.addEventListener("click", () =>
      document.getElementById("quickDialog")?.showModal(),
    );
  document.querySelectorAll("[data-collection-region]").forEach((card) => {
    card.addEventListener("click", (e) => {
      e.preventDefault();
      const targetRegion = card.getAttribute("data-collection-region");
      const btn = document.querySelector(`[data-region-filter="${targetRegion}"]`);
      if (btn) btn.click();
      document.getElementById("explore")?.scrollIntoView({ behavior: "smooth" });
    });
  });
}

function initDirectoryControls() {
  const cards = [...document.querySelectorAll("[data-region-card]")];
  if (!cards.length) return;
  const get = (id) => document.getElementById(id);
  const pills = [...document.querySelectorAll("[data-region-filter]")];
  const search = get("directorySearch");
  const toggle = get("toggleAllCardsBtn");
  const savedLink = document.querySelector(".saved");
  const key = "bharat.saved." + document.body.dataset.account;
  let saved = new Set();
  try {
    saved = new Set(JSON.parse(localStorage.getItem(key) || "[]"));
  } catch {}
  let region = "All",
    expanded = false;
  const highlights = ["taj_mahal", "alleppey", "hawa_mahal", "kedarnath"];
  const rank = (card) => {
    const index = highlights.indexOf(
      card.querySelector("img").src.split("/").pop().split(".")[0],
    );
    return index < 0 ? highlights.length : index;
  };
  cards.sort((a, b) => rank(a) - rank(b));
  document.querySelector(".places").append(...cards);
  const preview = get("previewPlace");
  document.querySelectorAll("[data-summary]").forEach((link) => {
    link.addEventListener("click", (event) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey)
        return;
      if (!preview) return;
      event.preventDefault();
      preview.querySelector("img").src = link.querySelector("img").src;
      get("previewTitle").textContent = link.querySelector("h3").textContent;
      preview.querySelector("span").textContent =
        link.querySelector(".location").textContent;
      preview.querySelector("p").textContent = link.dataset.summary;
      preview.querySelector("strong").textContent =
        "Best time to visit · " + link.querySelector("small").textContent;
      preview.querySelector("a").href = link.href;
      preview.showModal();
    });
  });

  function render() {
    const onlySaved = location.hash === "#saved";
    if (savedLink) {
      savedLink.classList.toggle("selected", onlySaved);
      savedLink.dataset.count = saved.size || "";
    }
    const discoverEl = document.querySelector(".discover");
    if (discoverEl) discoverEl.classList.toggle("selected", !onlySaved);
    const exploreH2 = document.querySelector("#explore h2");
    if (exploreH2) {
      exploreH2.textContent = onlySaved
        ? "Saved destinations"
        : "Explore destinations";
    }
    const query = search.value.toLowerCase().trim();
    const limited = !onlySaved && region === "All" && !query;
    let count = 0;
    for (const card of cards) {
      const marked = saved.has(card.dataset.key);
      card.querySelector("button").setAttribute("aria-pressed", marked);
      const match =
        (!onlySaved || marked) &&
        (region === "All" || region === card.dataset.regionCard) &&
        card.dataset.searchText.toLowerCase().includes(query);
      if (match) count++;
      card.hidden = !match || (limited && !expanded && count > 8);
    }
    for (const pill of pills) {
      const active = pill.dataset.regionFilter === region;
      pill.classList.toggle("active", active);
      pill.setAttribute("aria-pressed", active);
    }
    get("directoryCountLabel").textContent =
      count + (count === 1 ? " destination" : " destinations");
    toggle.hidden = !limited || count <= 8;
    toggle.textContent = expanded
      ? "Show fewer"
      : "View all " + count + " destinations";
    get("nothing").hidden = get("reset").hidden = !!count;
    get("nothing").textContent =
      onlySaved && !saved.size
        ? "Tap a heart on any destination to save it in this browser."
        : "No destinations match that search. Try another place or region.";
  }

  cards.forEach(
    (card) =>
      (card.querySelector("button").onclick = () => {
        const id = card.dataset.key;
        if (saved.has(id)) saved.delete(id);
        else saved.add(id);
        try {
          localStorage.setItem(key, JSON.stringify([...saved]));
        } catch {}
        render();
      }),
  );
  pills.forEach(
    (pill) =>
      (pill.onclick = () => {
        region = pill.dataset.regionFilter;
        render();
      }),
  );
  search.oninput = render;
  toggle.onclick = () => {
    expanded = !expanded;
    render();
    if (!expanded) get("explore").scrollIntoView();
  };
  function navigate() {
    region = "All";
    search.value = "";
    expanded = false;
    render();
    if (["#saved", "#explore"].includes(location.hash))
      get("explore").scrollIntoView();
  }
  window.addEventListener("hashchange", navigate);
  if (savedLink) {
    savedLink.onclick = () => {
      if (location.hash === "#saved") navigate();
    };
  }
  get("reset").onclick = () => {
    location.hash = "explore";
    navigate();
  };
  navigate();

  const scenes = [...document.querySelectorAll(".scene")];
  const dots = [...document.querySelectorAll(".dots button")];
  if (scenes.length && dots.length) {
    let current = 0;
    function slide(index) {
      current = (index + scenes.length) % scenes.length;
      scenes.forEach((scene, i) =>
        scene.classList.toggle("current", i === current),
      );
      dots.forEach((dot, i) => dot.setAttribute("aria-pressed", i === current));
      const placeEl = get("place");
      if (placeEl) placeEl.textContent = scenes[current].dataset.title;
    }
    dots.forEach((dot, i) => (dot.onclick = () => slide(i)));
    document
      .querySelectorAll("[data-step]")
      .forEach(
        (btn) => (btn.onclick = () => slide(current + Number(btn.dataset.step))),
      );
  }
}

function initDietFilters() {
  const pills = document.querySelectorAll("[data-diet-filter]");
  const cards = document.querySelectorAll("[data-diet-card]");
  if (!pills.length || !cards.length) return;

  pills.forEach((pill) => {
    pill.addEventListener("click", () => {
      const mode = pill.getAttribute("data-diet-filter");
      pills.forEach((p) => {
        p.classList.remove("active");
        p.setAttribute("aria-pressed", p === pill);
      });
      pill.classList.add("active");

      cards.forEach((card) => {
        const diet = card.getAttribute("data-diet-card") || "";
        if (mode === "All") {
          card.style.display = "";
        } else if (mode === "Veg") {
          card.style.display =
            diet.includes("Veg") && diet !== "Non-Veg" ? "" : "none";
        } else if (mode === "Non-Veg") {
          card.style.display = diet.includes("Non-Veg") ? "" : "none";
        }
      });
    });
  });
}

function initDropzone() {
  const dropzone = document.getElementById("photoDropzone");
  const fileInput = document.getElementById("photoInput");
  const preview = document.getElementById("photoPreview");
  const label = document.getElementById("dropzoneLabel");
  if (!dropzone || !fileInput) return;

  const clear = document.getElementById("clearPhoto");
  const url = document.getElementById("image_url");
  const form = fileInput.form;
  const submit = form.querySelector('[type="submit"]');
  const scanOverlay = document.getElementById("aiScanOverlay");
  const scanPreviewImg = document.getElementById("scanPreviewImg");
  const initialLabel = label.textContent;

  dropzone.onclick = (event) => {
    if (event.target !== fileInput) fileInput.click();
  };
  dropzone.onkeydown = (event) => {
    if (["Enter", " "].includes(event.key)) {
      event.preventDefault();
      fileInput.click();
    }
  };
  clear.onclick = () => {
    fileInput.value = "";
    preview.hidden = clear.hidden = true;
    preview.removeAttribute("src");
    label.textContent = initialLabel;
    url.disabled = false;
    dropzone.focus();
  };
  function selectPhoto() {
    const file = fileInput.files[0];
    if (!file) return clear.click();
    if (
      !["image/jpeg", "image/png", "image/webp"].includes(file.type) ||
      file.size > 10485760
    ) {
      clear.click();
      label.textContent = "Choose a JPG, PNG or WebP under 10 MB.";
      return;
    }
    clear.hidden = false;
    url.disabled = true;
    url.setCustomValidity("");
    showPreview(file, preview, label);
  }
  url.oninput = () => url.setCustomValidity("");
  form.onsubmit = (event) => {
    if (!fileInput.files.length && !url.value.trim()) {
      event.preventDefault();
      url.setCustomValidity("Choose a photo or enter an image link.");
      url.reportValidity();
      return;
    }
    submit.textContent = "Analyzing photo…";
    submit.disabled = true;
    if (scanOverlay) {
      if (scanPreviewImg) {
        if (preview && !preview.hidden && preview.src) {
          scanPreviewImg.src = preview.src;
          scanPreviewImg.hidden = false;
        } else if (url.value.trim()) {
          scanPreviewImg.src = url.value.trim();
          scanPreviewImg.hidden = false;
        } else {
          scanPreviewImg.hidden = true;
        }
      }
      scanOverlay.hidden = false;
    }
  };
  window.addEventListener("pageshow", () => {
    submit.disabled = false;
    submit.textContent = "Identify location";
    if (scanOverlay) scanOverlay.hidden = true;
  });

  fileInput.onchange = selectPhoto;

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag-over");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const files = e.dataTransfer?.files;
    if (files && files.length > 0) {
      fileInput.files = files;
      selectPhoto();
    }
  });
}

function showPreview(file, previewEl, labelEl) {
  if (labelEl) labelEl.textContent = `Selected: ${file.name}`;
  if (!previewEl) return;
  const reader = new FileReader();
  reader.onload = (ev) => {
    previewEl.src = ev.target.result;
    previewEl.hidden = false;
  };
  reader.readAsDataURL(file);
}

function initLocationToggle() {
  const btn = document.getElementById("useGpsBtn");
  const latField = document.getElementById("browserLat");
  const lonField = document.getElementById("browserLon");
  const statusEl = document.getElementById("gpsStatus");
  if (!btn || !latField || !lonField) return;

  btn.addEventListener("click", () => {
    if (latField.value) {
      latField.value = lonField.value = "";
      statusEl.textContent = "Location removed.";
      btn.textContent = "Attach my location";
      return;
    }
    if (!navigator.geolocation) {
      if (statusEl) statusEl.textContent = "Browser GPS is unavailable.";
      return;
    }
    if (statusEl) statusEl.textContent = "Detecting location…";
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        btn.textContent = "Remove location";
        latField.value = pos.coords.latitude.toFixed(6);
        lonField.value = pos.coords.longitude.toFixed(6);
        if (statusEl)
          statusEl.textContent = `GPS attached (${latField.value}, ${lonField.value})`;
      },
      () => {
        if (statusEl)
          statusEl.textContent = "Location declined — visual AI still works.";
      },
      { timeout: 6000 },
    );
  });
}

function initTabs() {
  const buttons = document.querySelectorAll("[data-tab-target]");
  const panels = document.querySelectorAll(".tab-panel");
  if (!buttons.length) return;

  buttons.forEach((btn) => {
    btn.setAttribute("aria-controls", btn.dataset.tabTarget);
    btn.setAttribute("aria-pressed", btn.classList.contains("active"));
    btn.addEventListener("click", () => {
      const targetId = btn.getAttribute("data-tab-target");
      buttons.forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-pressed", b === btn);
      });
      panels.forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const targetPanel = document.getElementById(targetId);
      if (targetPanel) targetPanel.classList.add("active");
    });
  });

  if (window.location.hash === "#reviews") {
    const revBtn = document.querySelector('[data-tab-target="tabReviews"]');
    if (revBtn) revBtn.click();
  }
}

function initChartSwitchers() {
  const btns = document.querySelectorAll("[data-chart-tab]");
  const panes = document.querySelectorAll("[data-chart-pane]");
  if (!btns.length || !panes.length) return;
  btns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-chart-tab");
      btns.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-pressed", active);
      });
      panes.forEach((p) => {
        p.hidden = p.getAttribute("data-chart-pane") !== target;
      });
    });
  });
}

function makeMarkerIcon(pt) {
  let color = "#0F766E";
  const idStr = String(pt.id || "");
  if (idStr === "dynamic-primary" || idStr === "primary" || pt.score !== undefined) {
    color = "#F59E0B";
  }
  return L.divIcon({
    className: "",
    html: `<div class="bl-pin" style="background:${color};"><span></span></div>`,
    iconSize: [28, 28],
    iconAnchor: [14, 27],
    popupAnchor: [0, -26],
  });
}

function initLeafletMap() {
  const mapEl = document.getElementById("travelMap");
  if (!mapEl) return;
  if (typeof L === "undefined") {
    mapEl.textContent = "Interactive map unavailable. Use Google Maps links for directions.";
    return;
  }

  let points = [];
  try {
    points = JSON.parse(mapEl.getAttribute("data-points") || "[]");
  } catch {
    points = [];
  }
  if (!points.length) {
    mapEl.textContent = "No verified coordinates available to plot on the map yet.";
    return;
  }

  const first = points[0];
  const map = L.map(mapEl).setView([first.lat, first.lon], 10);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 18,
    attribution: "&copy; OpenStreetMap contributors",
  }).addTo(map);

  const bounds = [];
  points.forEach((pt, idx) => {
    const marker = L.marker([pt.lat, pt.lon], { icon: makeMarkerIcon(pt) }).addTo(map);
    const label =
      pt.distance_km !== undefined && pt.distance_km !== null
        ? `<strong>${escapeHtml(pt.name)}</strong><br><span style="color:#64748B;">${pt.distance_km} km away</span>`
        : `<strong>${escapeHtml(pt.name)}</strong>${pt.score ? `<br><span style="color:#0F766E;font-weight:600;">Match: ${pt.score}%</span>` : ""}`;
    const linkHtml = pt.url
      ? `<br><a style="color:#0F766E;font-weight:600;" href="${pt.url}">Open place &rarr;</a>`
      : "";
    marker.bindPopup(label + linkHtml);
    if (idx === 0) marker.openPopup();
    bounds.push([pt.lat, pt.lon]);
  });

  if (bounds.length > 1) {
    map.fitBounds(bounds, { padding: [36, 36] });
  }
}

function initQrModal() {
  const openBtn = document.getElementById("openQrBtn");
  const modal = document.getElementById("qrModal");
  const qrBox = document.getElementById("qrBox");
  if (!openBtn || !modal) return;

  let rendered = false;
  openBtn.addEventListener("click", () => {
    if (["localhost", "127.0.0.1"].includes(location.hostname)) {
      modal.querySelector("p").textContent =
        "This preview runs on this computer only. To scan from a phone, open Destinex AI at a network-accessible address first.";
    }
    modal.showModal();
    if (!rendered && qrBox && typeof QRCode !== "undefined") {
      qrBox.innerHTML = "";
      new QRCode(qrBox, {
        text: window.location.origin + "/login",
        width: 180,
        height: 180,
        colorDark: "#102A43",
        colorLight: "#ffffff",
      });
      rendered = true;
    }
  });

  modal.addEventListener("click", (e) => {
    if (e.target === modal) modal.close();
  });
}

function fillDemoLogin() {
  const idInput = document.getElementById("loginIdentifier");
  const pwInput = document.getElementById("loginPassword");
  if (idInput && pwInput) {
    idInput.value = "asha@travel.local";
    pwInput.value = "travel123";
  }
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}