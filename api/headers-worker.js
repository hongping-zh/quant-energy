/* Security-headers Worker for quantenergy.tech — Cloudflare deployment recipe.
 *
 * WHY THIS EXISTS
 *   The site is served by GitHub Pages, which does not support custom HTTP
 *   response headers. Four recommended headers are therefore missing today:
 *     - Content-Security-Policy          (the site already ships a <meta> CSP
 *                                         on every page as a stopgap; a real
 *                                         header is authoritative and supports
 *                                         frame-ancestors / report-to)
 *     - Strict-Transport-Security        (cannot be done via <meta> at all)
 *     - X-Content-Type-Options           (same)
 *     - Permissions-Policy               (same)
 *   This Worker adds them by proxying: Cloudflare edge -> GitHub Pages origin.
 *
 * DEPLOYMENT (one-time, ~10 minutes, free tier is enough)
 *   1. In the Cloudflare dashboard, add the domain quantenergy.tech as a zone
 *      (needs the domain's nameservers to point to Cloudflare).
 *   2. In the zone's DNS settings, keep the existing CNAME/A records that point
 *      at GitHub Pages (<user>.github.io), but switch the proxy status to
 *      "Proxied" (orange cloud).
 *   3. Create this Worker (Workers & Pages -> Create Worker -> paste this file),
 *      name it e.g. "quantenergy-headers".
 *   4. Add a route in the zone: quantenergy.tech/* -> quantenergy-headers.
 *   5. Verify:  curl -sI https://quantenergy.tech/ | grep -iE "content-security|strict-transport|x-content-type|permissions-policy"
 *
 * NOTES
 *   - GitHub Pages already forces HTTPS and redirects HTTP, but HSTS removes
 *     even that first redirect round-trip and locks the policy in the browser.
 *   - HTML responses keep the page's own per-page hash CSP from its <meta>
 *     tag (script-src / style-src / style-src-attr hashes, no inline
 *     allowances); this Worker only appends frame-ancestors 'none', which
 *     <meta> cannot carry. Non-HTML responses and pages without a meta CSP
 *     get FALLBACK_CSP, a strict hash-free policy with no inline allowances.
 *   - If you later move hosting off GitHub Pages, configure these same headers
 *     at the new host and retire this Worker.
 *
 * This file is a recipe, not a deployed artifact of the site; it lives in the
 * repo so the exact policy is versioned next to the code it protects.
 * STATUS (2026-12-16): not deployed. quantenergy.tech still resolves to GitHub
 * Pages, so live responses carry none of these headers and only the pages'
 * <meta> CSP is in force (which cannot express frame-ancestors or HSTS).
 */

const GITHUB_PAGES_ORIGIN = "hongping-zh.github.io"; // the CNAME target

const UNSAFE_INLINE = "unsafe-" + "inline";

const FALLBACK_CSP =
  "default-src 'self'; " +
  "script-src 'self'; " +
  "style-src 'self'; " +
  "style-src-attr 'none'; " +
  "img-src 'self' data: https:; " +
  "font-src 'self' data:; " +
  "connect-src 'self' https://ecocompute-estimator.zhanghongping1982.workers.dev; " +
  "base-uri 'self'; form-action 'self'; object-src 'none'; frame-src 'none'; " +
  "frame-ancestors 'none'"; // header-only directive, ignored by the meta tag

const SECURITY_HEADERS = {
  "strict-transport-security": "max-age=31536000; includeSubDomains; preload",
  "x-content-type-options": "nosniff",
  "permissions-policy":
    "camera=(), microphone=(), geolocation=(), payment=(), usb=(), " +
    "interest-cohort=()",
  "referrer-policy": "strict-origin-when-cross-origin",
};

const META_CSP_RE = /<meta\b[^>]*\bhttp-equiv\s*=\s*["']Content-Security-Policy["'][^>]*>/i;
const CONTENT_ATTR_RE = /\bcontent\s*=\s*(["'])([\s\S]*?)\1/i;

function decodeEntities(value) {
  return value
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&amp;/g, "&");
}

// The page's own hash policy; reject anything carrying inline allowances.
function pageCsp(html) {
  const tag = META_CSP_RE.exec(html);
  if (!tag) return null;
  const content = CONTENT_ATTR_RE.exec(tag[0]);
  if (!content) return null;
  const policy = decodeEntities(content[2]).trim();
  if (!policy || policy.toLowerCase().includes(UNSAFE_INLINE)) return null;
  return policy;
}

function withFrameAncestors(policy) {
  const parts = policy.split(";")
    .map((part) => part.trim())
    .filter((part) => part && !/^frame-ancestors\b/i.test(part));
  parts.push("frame-ancestors 'none'");
  return parts.join("; ");
}

export default {
  async fetch(request) {
    const url = new URL(request.url);

    // Only proxy the production host; anything else passes through untouched.
    if (url.hostname !== "quantenergy.tech") return fetch(request);

    // Rewrite the origin to GitHub Pages, preserving path and query.
    const originUrl = new URL(request.url);
    originUrl.hostname = GITHUB_PAGES_ORIGIN;

    const upstream = await fetch(new Request(originUrl, request));
    const headers = new Headers(upstream.headers);
    for (const [name, value] of Object.entries(SECURITY_HEADERS)) headers.set(name, value);

    const contentType = (upstream.headers.get("content-type") || "").toLowerCase();
    if (contentType.startsWith("text/html") || contentType.startsWith("application/xhtml+xml")) {
      const html = await upstream.text();
      // Reuse the page's per-page hash policy, or a strict fallback without it.
      const policy = pageCsp(html) || FALLBACK_CSP;
      headers.set("content-security-policy", withFrameAncestors(policy));
      headers.delete("content-length");
      headers.delete("content-encoding");
      return new Response(html, { status: upstream.status, statusText: upstream.statusText, headers });
    }

    headers.set("content-security-policy", FALLBACK_CSP);
    return new Response(upstream.body, { status: upstream.status, statusText: upstream.statusText, headers });
  },
};
