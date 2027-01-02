import { useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Download, HardDrive, KeyRound, ShieldCheck } from 'lucide-react';
import riaHeroCard from '../assets/images/ria_hero_card_1798669365983.jpg';
import riaBrandIcon from '../assets/images/ria_brand_icon_1798669366030.jpg';

interface SignedOutScreenProps {
  onOpenAuth: (mode: 'signin' | 'signup') => void;
  onContinueOffline: () => void;
}

const SHOWCASE_SLIDES: Array<{
  title: string;
  caption: string;
  image?: string;
  alt: string;
}> = [
  {
    title: 'ria Workspace',
    caption: 'Model screenshot slot 1 — ready for your cropped preview',
    image: riaHeroCard,
    alt: 'Frosted optical glass layers representing ria neural architecture',
  },
  {
    title: 'Streaming Chat & Files',
    caption: 'Live HTML preview, .pdf, .doc, .txt, .css, .js, .svg & .png exports',
    alt: 'ria streaming chat and file workflow preview',
  },
  {
    title: 'Training Platform & Eval',
    caption: '128×48 Adam MLP, Code lessons, Dictionary & accuracy scorecard',
    alt: 'ria training platform preview',
  },
];

export function SignedOutScreen({ onOpenAuth, onContinueOffline }: SignedOutScreenProps) {
  const carouselRef = useRef<HTMLDivElement | null>(null);
  const [activeSlide, setActiveSlide] = useState(0);

  const scrollToSlide = (idx: number) => {
    const clamped = Math.max(0, Math.min(SHOWCASE_SLIDES.length - 1, idx));
    const el = carouselRef.current;
    if (!el) return;
    el.scrollTo({ left: clamped * el.clientWidth, behavior: 'smooth' });
    setActiveSlide(clamped);
  };

  return (
    <div className="min-h-screen bg-[#F7F8FA] dark:bg-[#0B0F17] flex flex-col">
      <header className="h-16 px-6 md:px-10 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between gap-4 bg-white dark:bg-[#0F1623]">
        <span className="font-display text-lg font-bold tracking-tight text-slate-900 dark:text-white whitespace-nowrap shrink-0">
          ria
        </span>
        <nav className="hidden md:flex items-center gap-6 text-sm text-slate-600 dark:text-slate-400">
          <a href="#capabilities" className="hover:text-slate-900 dark:hover:text-white transition-colors whitespace-nowrap shrink-0">
            Capabilities
          </a>
          <a href="#offline" className="hover:text-slate-900 dark:hover:text-white transition-colors whitespace-nowrap shrink-0">
            Offline WASM
          </a>
          <a href="#developers" className="hover:text-slate-900 dark:hover:text-white transition-colors whitespace-nowrap shrink-0">
            API Platform
          </a>
          <a href="#billing" className="hover:text-slate-900 dark:hover:text-white transition-colors whitespace-nowrap shrink-0">
            Paystack Billing
          </a>
        </nav>
        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => onOpenAuth('signin')}
            className="px-3.5 py-2 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 rounded-lg transition-colors whitespace-nowrap"
          >
            Log in
          </button>
          <button
            type="button"
            onClick={() => onOpenAuth('signup')}
            className="px-3.5 py-2 text-xs font-medium bg-slate-900 dark:bg-white text-white dark:text-slate-900 rounded-lg hover:bg-slate-800 dark:hover:bg-slate-200 transition-colors whitespace-nowrap"
          >
            Sign up
          </button>
        </div>
      </header>

      <main className="flex-1 max-w-6xl w-full mx-auto px-6 md:px-10 py-10 md:py-16 flex flex-col gap-12">
        <section className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-stretch">
          <div className="lg:col-span-6 flex flex-col justify-center gap-6">
            <div className="flex items-center gap-3">
              <img
                src={riaBrandIcon}
                alt="ria brand icon"
                referrerPolicy="no-referrer"
                className="w-10 h-10 rounded-lg object-cover border border-slate-200 dark:border-slate-700"
              />
              <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
                Open-source multimodal LLM workspace
              </span>
            </div>

            <h1 className="font-display text-3xl md:text-5xl font-semibold tracking-tight text-slate-900 dark:text-white leading-tight [text-wrap:balance]">
              Fast thinking, browser memory, and developer APIs in one workspace.
            </h1>

            <p className="text-base text-slate-600 dark:text-slate-400 leading-relaxed max-w-xl">
              Chat with ria Cloud Brain right away without signing in, or create an account to save chats, download offline models, and issue OpenAI-compatible API keys.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <button
                type="button"
                onClick={() => onOpenAuth('signin')}
                className="h-[44px] px-5 text-sm font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg transition-colors whitespace-nowrap shrink-0"
              >
                Log in
              </button>
              <button
                type="button"
                onClick={() => onOpenAuth('signup')}
                className="h-[44px] px-5 text-sm font-medium bg-slate-900 dark:bg-white text-white dark:text-slate-900 rounded-lg hover:bg-slate-800 dark:hover:bg-slate-200 transition-colors whitespace-nowrap shrink-0"
              >
                Sign up
              </button>
              <button
                type="button"
                onClick={onContinueOffline}
                className="h-[44px] px-5 text-sm font-medium text-slate-700 dark:text-slate-200 bg-white dark:bg-[#131b2b] border border-slate-300 dark:border-slate-700 rounded-lg hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
              >
                Chat with ria (no sign-in)
              </button>
            </div>

            <p className="text-xs text-slate-500 dark:text-slate-400">
              Guest chats use Cloud Brain and are never saved — they disappear when you close the browser or app.
            </p>
          </div>

          <div className="lg:col-span-6 flex flex-col gap-3">
            <div className="relative rounded-xl overflow-hidden border border-slate-200 dark:border-slate-800 bg-slate-900 min-h-[280px] flex-1">
              <div
                ref={carouselRef}
                onScroll={(e) => {
                  const el = e.currentTarget;
                  if (el.clientWidth > 0) {
                    const nextIdx = Math.round(el.scrollLeft / el.clientWidth);
                    if (nextIdx !== activeSlide) setActiveSlide(nextIdx);
                  }
                }}
                className="flex w-full h-full overflow-x-auto snap-x snap-mandatory scroll-smooth [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
              >
                {SHOWCASE_SLIDES.map((slide) => (
                  <div
                    key={slide.title}
                    className="w-full shrink-0 snap-center relative min-h-[280px] flex flex-col justify-end"
                  >
                    {slide.image ? (
                      <img
                        src={slide.image}
                        alt={slide.alt}
                        referrerPolicy="no-referrer"
                        className="w-full h-full object-cover absolute inset-0"
                      />
                    ) : (
                      <div className="absolute inset-0 bg-gradient-to-br from-slate-900 via-blue-950 to-slate-900 flex flex-col items-center justify-center p-8 text-center">
                        <div className="font-display text-lg font-semibold text-white">{slide.title}</div>
                        <p className="text-xs text-slate-300 mt-1.5 max-w-xs">{slide.caption}</p>
                      </div>
                    )}
                    <div className="relative z-10 px-4 py-3 bg-gradient-to-t from-slate-950/85 via-slate-950/45 to-transparent text-white">
                      <div className="text-xs font-semibold">{slide.title}</div>
                      <div className="text-[11px] text-slate-200/90">{slide.caption}</div>
                    </div>
                  </div>
                ))}
              </div>

              <button
                type="button"
                aria-label="Previous screenshot"
                onClick={() => scrollToSlide(activeSlide - 1)}
                disabled={activeSlide === 0}
                className="absolute left-2.5 top-1/2 -translate-y-1/2 z-20 w-8 h-8 rounded-full bg-slate-950/65 hover:bg-slate-950/85 text-white flex items-center justify-center disabled:opacity-30 transition-opacity"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
              <button
                type="button"
                aria-label="Next screenshot"
                onClick={() => scrollToSlide(activeSlide + 1)}
                disabled={activeSlide === SHOWCASE_SLIDES.length - 1}
                className="absolute right-2.5 top-1/2 -translate-y-1/2 z-20 w-8 h-8 rounded-full bg-slate-950/65 hover:bg-slate-950/85 text-white flex items-center justify-center disabled:opacity-30 transition-opacity"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
            </div>

            <div className="flex items-center justify-center gap-2">
              {SHOWCASE_SLIDES.map((s, idx) => (
                <button
                  key={s.title}
                  type="button"
                  aria-label={`View slide ${idx + 1}: ${s.title}`}
                  onClick={() => scrollToSlide(idx)}
                  className={`h-1.5 rounded-full transition-all ${
                    activeSlide === idx
                      ? 'w-6 bg-blue-600 dark:bg-blue-400'
                      : 'w-2 bg-slate-300 dark:bg-slate-700 hover:bg-slate-400'
                  }`}
                />
              ))}
            </div>
          </div>
        </section>

        <section
          id="capabilities"
          className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 border-t border-slate-200 dark:border-slate-800 pt-10"
        >
          <div className="space-y-2">
            <HardDrive className="w-5 h-5 text-blue-600 dark:text-blue-400" />
            <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              WebAssembly & IndexedDB
            </h2>
            <p className="text-sm text-slate-600 dark:text-slate-400 leading-relaxed">
              Runs a compiled WebAssembly cosine-similarity kernel in your browser for offline semantic memory search and file creation.
            </p>
          </div>
          <div id="offline" className="space-y-2">
            <KeyRound className="w-5 h-5 text-blue-600 dark:text-blue-400" />
            <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              API Keys & Sandbox
            </h2>
            <p className="text-sm text-slate-600 dark:text-slate-400 leading-relaxed">
              Issue SHA-256 hashed developer keys with per-key RPM, TPM, and daily token limits, backed by an OpenAI-compatible REST endpoint.
            </p>
          </div>
          <div id="developers" className="space-y-2">
            <ShieldCheck className="w-5 h-5 text-blue-600 dark:text-blue-400" />
            <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              Paystack Token Billing
            </h2>
            <p className="text-sm text-slate-600 dark:text-slate-400 leading-relaxed">
              Every inference request records input, output, and thinking tokens in real time with Paystack checkout and transaction verification.
            </p>
          </div>
          <div id="billing" className="space-y-2">
            <Download className="w-5 h-5 text-blue-600 dark:text-blue-400" />
            <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              Open Source & Exportable
            </h2>
            <p className="text-sm text-slate-600 dark:text-slate-400 leading-relaxed">
              Download the standalone offline HTML bundle or full ZIP repository at any time, or deploy globally on Netlify or Firebase Hosting.
            </p>
          </div>
        </section>
      </main>
    </div>
  );
}
