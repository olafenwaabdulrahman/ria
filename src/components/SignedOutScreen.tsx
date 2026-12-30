import { Download, HardDrive, KeyRound, ShieldCheck } from 'lucide-react';

interface SignedOutScreenProps {
  onGoogleSignIn: () => void;
  onContinueOffline: () => void;
  isSigningIn: boolean;
  authNotice: string | null;
}

export function SignedOutScreen({
  onGoogleSignIn,
  onContinueOffline,
  isSigningIn,
  authNotice,
}: SignedOutScreenProps) {
  return (
    <div className="min-h-screen bg-[#F7F8FA] dark:bg-[#0B0F17] flex flex-col">
      <header className="h-16 px-6 md:px-10 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between gap-8 bg-white dark:bg-[#0F1623]">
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
        <button
          onClick={onGoogleSignIn}
          disabled={isSigningIn}
          className="px-4 py-2 text-xs font-medium bg-slate-900 dark:bg-white text-white dark:text-slate-900 rounded-lg hover:bg-slate-800 dark:hover:bg-slate-200 transition-colors whitespace-nowrap shrink-0 disabled:opacity-60"
        >
          {isSigningIn ? 'Signing in...' : 'Sign in'}
        </button>
      </header>

      <main className="flex-1 max-w-6xl w-full mx-auto px-6 md:px-10 py-12 md:py-16 flex flex-col gap-12">
        <section className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-stretch">
          <div className="lg:col-span-6 flex flex-col justify-center gap-6">
            <div className="flex items-center gap-3">
              <img
                src="/src/assets/images/ria_assistant_emblem_1798555468376.jpg"
                alt="ria geometric emblem"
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
              Chat with images, PDFs, audio, and live web search. Run offline with WebAssembly and IndexedDB. Generate SHA-256 developer API keys with customizable rate limits and Paystack token billing.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-2">
              <button
                type="button"
                onClick={onGoogleSignIn}
                disabled={isSigningIn}
                className="gsi-material-button"
              >
                <div className="gsi-material-button-content-wrapper">
                  <div className="gsi-material-button-icon">
                    <svg version="1.1" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" style={{ display: 'block' }}>
                      <path fill="#EA4335" d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z" />
                      <path fill="#4285F4" d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z" />
                      <path fill="#FBBC05" d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z" />
                      <path fill="#34A853" d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z" />
                    </svg>
                  </div>
                  <span className="gsi-material-button-contents">
                    {isSigningIn ? 'Connecting...' : 'Sign in with Google'}
                  </span>
                </div>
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

            {authNotice && (
              <p className="text-sm text-rose-600 dark:text-rose-400">
                {authNotice}
              </p>
            )}
          </div>

          <div className="lg:col-span-6 rounded-xl overflow-hidden border border-slate-200 dark:border-slate-800 bg-slate-200 dark:bg-slate-900 min-h-[280px]">
            <img
              src="/src/assets/images/ria_workspace_hero_1798555468117.jpg"
              alt="Frosted glass and brushed aluminum layered architecture representing ria"
              referrerPolicy="no-referrer"
              className="w-full h-full object-cover"
            />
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
              Download the standalone offline HTML bundle or full ZIP repository at any time, or deploy globally with Firebase Hosting.
            </p>
          </div>
        </section>
      </main>
    </div>
  );
}
