/* ==========================================================
   NYC Listing Type Predictor – script.js
   Vanilla JS. Talks to the FastAPI backend: POST /predict
   ========================================================== */

"use strict";

/* ---------- 1. Configuration ---------- */

// Change this to your deployed backend URL when you go live.
const API_BASE_URL = "http://127.0.0.1:8000";
const PREDICT_URL = `${API_BASE_URL}/predict`;
const REQUEST_TIMEOUT_MS = 20000;

/*
 * Field definitions. They mirror the NycData Pydantic schema in main.py:
 *   type  : "int" | "float" | "text" | "select"
 *   min / max         : inclusive bounds (ge / le)
 *   exclusiveMin      : exclusive lower bound (gt)
 */
const FIELDS = [
  { id: "neighbourhood_group", label: "Borough",        type: "select" },
  { id: "neighbourhood",       label: "Neighbourhood",  type: "text" },
  { id: "latitude",            label: "Latitude",       type: "float", min: -90,  max: 90 },
  { id: "longitude",           label: "Longitude",      type: "float", min: -180, max: 180 },
  { id: "price",               label: "Price",          type: "float", exclusiveMin: 0 },
  { id: "minimum_nights",      label: "Minimum nights", type: "int",   min: 1, max: 365 },
  { id: "number_of_reviews",   label: "Total reviews",  type: "int",   min: 0 },
  { id: "reviews_per_month",   label: "Reviews per month", type: "float", min: 0 },
  { id: "calculated_host_listings_count", label: "Listings by this host", type: "int", min: 0 },
  { id: "availability_365",    label: "Days available", type: "int",   min: 0, max: 365 },
];

// Sample listing (taken from your notebook's X_test.iloc[1]).
const SAMPLE_INPUT = {
  neighbourhood_group: "Brooklyn",
  neighbourhood: "Crown Heights",
  latitude: 40.67658,
  longitude: -73.9444,
  price: 100,
  minimum_nights: 1,
  number_of_reviews: 0,
  reviews_per_month: 0,
  calculated_host_listings_count: 2,
  availability_365: 83,
};

// Suggestions for the neighbourhood box. Free text is still accepted.
const NEIGHBOURHOODS = {
  "Bronx": ["Fordham", "Kingsbridge", "Mott Haven", "Concourse", "Riverdale", "Williamsbridge", "Port Morris", "Morris Heights", "Longwood", "Woodlawn"],
  "Brooklyn": ["Williamsburg", "Bedford-Stuyvesant", "Bushwick", "Crown Heights", "Greenpoint", "Park Slope", "Flatbush", "Clinton Hill", "Prospect-Lefferts Gardens", "East Flatbush", "Fort Greene", "Sunset Park", "Bay Ridge", "Brooklyn Heights", "Kensington", "Red Hook", "DUMBO", "Coney Island"],
  "Manhattan": ["Harlem", "Upper West Side", "Hell's Kitchen", "East Village", "Upper East Side", "Midtown", "East Harlem", "Lower East Side", "Washington Heights", "Chelsea", "West Village", "Greenwich Village", "SoHo", "Financial District", "Murray Hill", "Chinatown", "Gramercy", "Tribeca", "Nolita", "Inwood"],
  "Queens": ["Astoria", "Long Island City", "Flushing", "Ridgewood", "Sunnyside", "Ditmars Steinway", "Jamaica", "Woodside", "Jackson Heights", "Elmhurst", "Forest Hills", "Rockaway Beach", "Corona"],
  "Staten Island": ["St. George", "Tompkinsville", "Stapleton", "New Springville", "Great Kills", "Tottenville", "Port Richmond", "West Brighton"],
};

// Friendly descriptions for the room types the model can return.
const ROOM_TYPE_INFO = {
  "Entire home/apt": "The guest rents the whole place and has it entirely to themselves.",
  "Private room":    "The guest has a private room but may share common areas with the host.",
  "Shared room":     "The guest sleeps in a space that is shared with other people.",
};

/* ---------- 2. DOM references ---------- */

const form        = document.getElementById("predictForm");
const predictBtn  = document.getElementById("predictBtn");
const clearBtn    = document.getElementById("clearBtn");
const sampleBtn   = document.getElementById("sampleBtn");
const againBtn    = document.getElementById("againBtn");
const errorBanner = document.getElementById("errorBanner");
const boroughEl   = document.getElementById("neighbourhood_group");
const datalistEl  = document.getElementById("neighbourhoodList");

const states = {
  idle:    document.getElementById("stateIdle"),
  loading: document.getElementById("stateLoading"),
  result:  document.getElementById("stateResult"),
};
const resultValue = document.getElementById("resultValue");
const resultDesc  = document.getElementById("resultDesc");

let isSubmitting = false;   // guards against double submission

/* ---------- 3. UI helpers ---------- */

/** Show one state of the result card (idle | loading | result). */
function showState(name) {
  Object.entries(states).forEach(([key, el]) => { el.hidden = key !== name; });
}

function showBanner(message) {
  errorBanner.textContent = message;
  errorBanner.hidden = false;
  errorBanner.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function hideBanner() {
  errorBanner.hidden = true;
  errorBanner.textContent = "";
}

/** Disable the form and show the spinner while a request is running. */
function setLoading(loading) {
  isSubmitting = loading;
  predictBtn.disabled = loading;
  predictBtn.classList.toggle("is-loading", loading);
  predictBtn.querySelector(".btn__label").textContent = loading ? "Predicting…" : "Predict room type";
  sampleBtn.disabled = loading;
  clearBtn.disabled = loading;
}

/** Update the neighbourhood suggestion list for the chosen borough. */
function updateNeighbourhoodSuggestions() {
  const options = NEIGHBOURHOODS[boroughEl.value] || [];
  datalistEl.innerHTML = "";
  options.forEach((name) => {
    const opt = document.createElement("option");
    opt.value = name;
    datalistEl.appendChild(opt);
  });
}

/* ---------- 4. Validation ---------- */

function setFieldError(id, message) {
  const input = document.getElementById(id);
  const errorEl = document.querySelector(`[data-error-for="${id}"]`);
  input.closest(".field").classList.toggle("field--invalid", Boolean(message));
  input.setAttribute("aria-invalid", message ? "true" : "false");
  if (errorEl) errorEl.textContent = message || "";
}

/** Validate a single field. Returns an error message, or "" when valid. */
function validateField(def) {
  const raw = document.getElementById(def.id).value.trim();

  if (raw === "") return `${def.label} is required.`;
  if (def.type === "select" || def.type === "text") return "";

  const value = Number(raw);
  if (!Number.isFinite(value)) return `${def.label} must be a number.`;
  if (def.type === "int" && !Number.isInteger(value)) return `${def.label} must be a whole number.`;

  if (def.exclusiveMin !== undefined && value <= def.exclusiveMin) {
    return `${def.label} must be greater than ${def.exclusiveMin}.`;
  }
  if (def.min !== undefined && value < def.min) return `${def.label} must be at least ${def.min}.`;
  if (def.max !== undefined && value > def.max) return `${def.label} must be at most ${def.max}.`;
  return "";
}

/** Validate every field; focus the first invalid one. Returns true when all are valid. */
function validateForm() {
  let firstInvalid = null;
  FIELDS.forEach((def) => {
    const message = validateField(def);
    setFieldError(def.id, message);
    if (message && !firstInvalid) firstInvalid = def.id;
  });
  if (firstInvalid) document.getElementById(firstInvalid).focus();
  return firstInvalid === null;
}

/* ---------- 5. Build request payload ---------- */

/** Read the form and return an object matching the NycData schema exactly. */
function buildPayload() {
  const payload = {};
  FIELDS.forEach((def) => {
    const raw = document.getElementById(def.id).value.trim();
    payload[def.id] = (def.type === "int" || def.type === "float") ? Number(raw) : raw;
  });
  return payload;
}

/* ---------- 6. API call ---------- */

/** Turn a FastAPI error response into a readable sentence. */
async function readApiError(response) {
  let body = null;
  try { body = await response.json(); } catch (_) { /* not JSON */ }

  // 422: FastAPI validation errors -> detail is an array
  if (response.status === 422 && body && Array.isArray(body.detail)) {
    const parts = body.detail.map((d) => {
      const field = Array.isArray(d.loc) ? d.loc[d.loc.length - 1] : "input";
      return `${field}: ${d.msg}`;
    });
    return `The server rejected some values. ${parts.join("; ")}`;
  }
  if (body && typeof body.detail === "string") return body.detail;
  return `The server returned an error (HTTP ${response.status}).`;
}

/** POST the payload to /predict. Resolves with the parsed JSON response. */
async function requestPrediction(payload) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  try {
    const response = await fetch(PREDICT_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    if (!response.ok) throw new Error(await readApiError(response));
    return await response.json();
  } catch (err) {
    if (err.name === "AbortError") {
      throw new Error("The request took too long. Check that the API is running, then try again.");
    }
    if (err instanceof TypeError) {   // fetch() network failure or CORS block
      throw new Error(`Could not reach the API at ${API_BASE_URL}. Make sure the FastAPI server is running and CORS is enabled.`);
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

/* ---------- 7. Event handlers ---------- */

async function handleSubmit(event) {
  event.preventDefault();
  if (isSubmitting) return;          // prevent multiple submissions
  hideBanner();
  if (!validateForm()) return;

  setLoading(true);
  showState("loading");

  try {
    const data = await requestPrediction(buildPayload());

    if (!data || typeof data.room_type !== "string") {
      throw new Error("The API replied, but the response did not include a room type.");
    }
    resultValue.textContent = data.room_type;
    resultDesc.textContent = ROOM_TYPE_INFO[data.room_type] || "This is the room type predicted by the model.";
    showState("result");
  } catch (err) {
    showState("idle");
    showBanner(err.message);
  } finally {
    setLoading(false);
  }
}

function resetForm() {
  form.reset();
  FIELDS.forEach((def) => setFieldError(def.id, ""));
  updateNeighbourhoodSuggestions();
  hideBanner();
  showState("idle");
}

function fillSample() {
  FIELDS.forEach((def) => {
    document.getElementById(def.id).value = SAMPLE_INPUT[def.id];
    setFieldError(def.id, "");
  });
  updateNeighbourhoodSuggestions();
  hideBanner();
}

function handleAgain() {
  resetForm();
  document.getElementById("predict").scrollIntoView({ behavior: "smooth", block: "start" });
  boroughEl.focus({ preventScroll: true });
}

/* ---------- 8. Wire everything up ---------- */

form.addEventListener("submit", handleSubmit);
clearBtn.addEventListener("click", resetForm);
sampleBtn.addEventListener("click", fillSample);
againBtn.addEventListener("click", handleAgain);
boroughEl.addEventListener("change", updateNeighbourhoodSuggestions);

// Clear a field's error as soon as the user edits it.
FIELDS.forEach((def) => {
  const el = document.getElementById(def.id);
  el.addEventListener("input", () => setFieldError(def.id, ""));
});
