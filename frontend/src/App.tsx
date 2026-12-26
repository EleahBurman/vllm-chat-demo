import { useEffect, useRef, useState, type FormEvent } from 'react'
import ReactMarkdown from 'react-markdown'

const paths = {
  terminal: 'm5 7 5 5-5 5m8 0h6',
  code: 'm8 6-6 6 6 6m8-12 6 6-6 6m-2-15-4 18',
  layers: 'm12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5m-18 4 9 5 9-5',
  box: 'm12 3 8 4.5v9L12 21l-8-4.5v-9L12 3Zm-8 4.5 8 4.5 8-4.5M12 12v9',
  diagonal: 'M7 17 17 7M7 7h10v10',
  plus: 'M12 5v14M5 12h14',
  chevron: 'm6 9 6 6 6-6',
  send: 'm22 2-7 20-4-9-9-4 20-7ZM22 2 11 13',
  alert: 'M12 8v4m0 4h.01M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0Z',
  check: 'm5 12 4 4L19 6',
  chip: 'M8 3v3m8-3v3M8 18v3m8-3v3M3 8h3m-3 8h3m12-8h3m-3 8h3M8 6h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2Zm2 4h4v4h-4z',
  heart: 'M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z',
  heartCrack: 'M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z M12 13l-1-1 2-2-3-3 2-2',
}

function Icon({ name, size = 18 }: { name: keyof typeof paths; size?: number }) {
  return (
    <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round" className="shrink-0">
      <path d={paths[name]} />
    </svg>
  )
}

const examples = [
  {
    icon: 'heart',
    title: 'They left me on read',
    description: 'Two hours, no reply. Should I panic?',
    prompt: 'They left me on read for two hours. What should I do?',
  },
  {
    icon: 'alert',
    title: 'Meeting the parents',
    description: 'First dinner with their family this weekend.',
    prompt: "I'm meeting my partner's parents this weekend. Any advice?",
  },
  {
    icon: 'check',
    title: 'Should we move in?',
    description: 'Six months in, and they asked.',
    prompt: "We've been dating six months and they want to move in together. Should we?",
  },
] as const

function Welcome({ onPrompt }: { onPrompt: (prompt: string) => void }) {
  return (
    <div className="m-auto w-full max-w-[488px] py-5 sm:py-6">
      <div className="text-center">
        <div className="relative isolate mx-auto mb-4 grid size-[78px] place-items-center sm:mb-5">
          <svg aria-hidden="true" viewBox="0 0 100 88" className="pointer-events-none absolute left-1/2 top-1/2 -z-10 w-[100px] -translate-1/2 text-[#eac7d1]" fill="none">
            <rect x="12" y="6" width="76" height="76" rx="23" stroke="currentColor" strokeDasharray="3 4" />
            <rect x="19" y="13" width="62" height="62" rx="19" stroke="currentColor" />
            <path d="M90 13h8m-4-4v8M2 70h8m-4-4v8" stroke="currentColor" strokeLinecap="round" />
            <circle cx="91" cy="67" r="2" fill="currentColor" />
            <circle cx="7" cy="25" r="2" fill="currentColor" />
          </svg>
          <span className="grid size-[50px] place-items-center rounded-[15px] bg-accent-wash text-accent"><Icon name="heartCrack" size={26} /></span>
        </div>
        <p className="mb-2 font-mono text-xs font-semibold tracking-[.18em] text-accent uppercase">Bad relationship advice</p>
        <h2 className="text-[32px] leading-[1.12] font-bold tracking-[-.055em] sm:text-[42px]">Nu, what is the problem now?</h2>
        <p className="mx-auto mt-3 max-w-[380px] text-[15px] leading-6 text-muted">I am Anastasia. Tell me about your love life, and I will explain why everyone is plotting against you. 🙄</p>
        <p className="mx-auto mt-2 max-w-[440px] font-mono text-[10px] leading-4 text-muted/80">
          <span className="text-accent">blin</span> = dang · <span className="text-accent">nu</span> = well… · <span className="text-accent">bozhe moi</span> = oh my god · <span className="text-accent">davai</span> = come on · <span className="text-accent">nichego</span> = whatever · <span className="text-accent">molodets</span> = well done
        </p>
      </div>
      <div className="mt-6 sm:mt-8">
        <p className="mb-2.5 font-mono text-xs font-medium tracking-[.13em] text-muted uppercase">Try a prompt</p>
        <ul className="grid gap-2">
          {examples.map(({ icon, title, description, prompt }) => (
            <li key={title}>
              <button type="button" onClick={() => onPrompt(prompt)} className="group flex min-h-[62px] w-full cursor-pointer items-center gap-3 rounded-xl border border-line bg-white px-3 py-2.5 text-left transition-colors hover:border-[#dd9bad] hover:bg-[#fffbfc] sm:px-3.5">
                <span className="grid size-9 shrink-0 place-items-center rounded-lg bg-accent-wash text-accent"><Icon name={icon} size={17} /></span>
                <span className="min-w-0 flex-1">
                  <span className="block text-sm font-bold">{title}</span>
                  <span className="block text-sm leading-[1.35] text-muted">{description}</span>
                </span>
                <span className="text-muted group-hover:text-accent"><Icon name="diagonal" size={16} /></span>
              </button>
            </li>
          ))}
        </ul>
      </div>
    </div>
  )
}

type Message = { role: 'user' | 'model'; text: string }
type Rating = 'up' | 'down'

// The crisis reply is sincere, so it should never be read in the comedy accent
const CRISIS_REPLY_START = "I'm dropping the act"

function speak(text: string) {
  if (!('speechSynthesis' in window)) return
  window.speechSynthesis.cancel() // stop anything already playing

  // Emoji and Markdown symbols sound silly read aloud, so remove them
  const clean = text
    .replace(/[\p{Extended_Pictographic}\u200d\ufe0f]/gu, '')
    .replace(/[*_#`]/g, '')

  const utterance = new SpeechSynthesisUtterance(clean)
    // Prefer the most natural-sounding Russian voice the device has
  const voices = window.speechSynthesis.getVoices().filter((v) => v.lang.startsWith('ru'))
  const russian =
    voices.find((v) => /premium|enhanced|natural|neural/i.test(v.name)) ??
    voices.find((v) => /google/i.test(v.name)) ??
    voices[0]
  if (russian) {
    utterance.voice = russian
    utterance.lang = russian.lang
  }
  utterance.rate = 1
  utterance.pitch = 0.9
  window.speechSynthesis.speak(utterance)
}

function MessageBubble({ role, text, rating, onRate }: Message & { rating?: Rating; onRate?: (rating: Rating) => void }) {
  const isUser = role === 'user'
  const canSpeak = !isUser && !text.startsWith(CRISIS_REPLY_START)
  return (
    <div className={`flex items-start gap-2.5 ${isUser ? 'justify-end' : ''}`}>
      {!isUser && <span className="mt-1 grid size-8 shrink-0 place-items-center rounded-lg bg-accent-wash text-accent"><Icon name="heart" size={16} /></span>}
      <div className="min-w-0 max-w-[87%]">
        <p className={`mb-1.5 font-mono text-xs font-medium text-muted ${isUser ? 'text-right' : ''}`}>{isUser ? 'You' : 'Anastasia'}</p>
        <div className={`rounded-2xl px-4 py-3 text-[15px] leading-6 [overflow-wrap:anywhere] ${isUser ? 'whitespace-pre-wrap rounded-tr-sm bg-accent text-white' : 'rounded-tl-sm border border-line bg-white'}`}>
          {isUser ? text : <div className="prose prose-sm max-w-none"><ReactMarkdown>{text}</ReactMarkdown></div>}
        </div>
        {!isUser && onRate && (
          <div className="mt-1.5 flex flex-wrap items-center gap-1">
            {canSpeak && (
              <button
                type="button"
                aria-label="Hear Anastasia say it"
                onClick={() => speak(text)}
                className="grid size-10 cursor-pointer place-items-center rounded-lg text-base transition-colors hover:bg-accent-wash sm:size-8"
              >
                🔊
              </button>
            )}
            {(['up', 'down'] as const).map((value) => (
              <button
                key={value}
                type="button"
                disabled={rating !== undefined}
                aria-pressed={rating === value}
                aria-label={value === 'up' ? 'Good reply' : 'Bad reply'}
                onClick={() => onRate(value)}
                className={`grid size-10 cursor-pointer place-items-center rounded-lg text-base transition-colors hover:bg-accent-wash disabled:cursor-default sm:size-8 ${rating === value ? 'bg-accent-wash' : rating ? 'opacity-40' : ''}`}
              >
                {value === 'up' ? '👍' : '👎'}
              </button>
            ))}
            {rating && (
              <span className="ml-1 font-mono text-xs text-muted">
                {rating === 'up' ? 'Anastasia will remember this. 😏' : 'Nichego. She will pretend this never happened.'}
              </span>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

export default function App() {
  // null means we haven't heard back from /health yet
  const [online, setOnline] = useState<boolean | null>(null)
  const [model, setModel] = useState('')
  const [draft, setDraft] = useState('')
  const [messages, setMessages] = useState<Message[]>([])
  const [pending, setPending] = useState<string | null>(null)
  const [failed, setFailed] = useState<string | null>(null)
  const [ratings, setRatings] = useState<Record<number, Rating>>({})
  const input = useRef<HTMLTextAreaElement>(null)
  const log = useRef<HTMLDivElement>(null)

  // Chrome loads voices lazily, so ask for them early so the Russian voice is ready
  useEffect(() => {
    if (!('speechSynthesis' in window)) return
    window.speechSynthesis.getVoices()
    const load = () => window.speechSynthesis.getVoices()
    window.speechSynthesis.addEventListener('voiceschanged', load)
    return () => window.speechSynthesis.removeEventListener('voiceschanged', load)
  }, [])

  // Ask the API whether the model is up, now and every 10 seconds
  useEffect(() => {
    function check() {
      fetch('/health')
        .then((res) => {
          if (!res.ok) throw new Error()
          return res.json()
        })
        .then((data) => {
          setOnline(data.model_online)
          setModel(data.model.split('/').pop() ?? data.model)
        })
        .catch(() => setOnline(false))
    }

    check()
    const id = window.setInterval(check, 10000)
    return () => window.clearInterval(id)
  }, [])

  // Send the pending message to the real API
  useEffect(() => {
    if (pending === null) return

    let cancelled = false

    fetch('/chat', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        message: pending,
        history: messages.slice(0, -1).map((m) => ({
          role: m.role === 'model' ? 'assistant' : 'user',
          content: m.text,
        })),
      }),
    })
            .then(async (res) => {
        if (res.status === 429) {
          return { reply: 'Blin, you talk too much. 🙄 Wait one minute, then tell me your problems again.' }
        }
        if (res.status === 503) {
          const data = await res.json().catch(() => ({}))
          if (String(data.detail).includes('busy')) {
            return { reply: 'Bozhe moi, too many people with problems today. 🙄 Try me again in a minute.' }
          }
        }
        if (!res.ok) throw new Error()
        return res.json()
      })
      .then((data) => {
        if (!cancelled) {
          setMessages((current) => [
            ...current,
            { role: 'model', text: data.reply },
          ])
          setPending(null)
        }
      })
      .catch(() => {
        if (!cancelled) {
          setFailed(pending)
          setPending(null)
          setOnline(false)
        }
      })

    return () => {
      cancelled = true
    }
  }, [pending, messages])

  useEffect(() => {
    if (messages.length && log.current) log.current.scrollTop = log.current.scrollHeight
  }, [messages, pending, failed, online])

  function send(text: string) {
    const prompt = text.trim()
    if (!prompt || pending !== null) return
    setMessages((current) => [...current, { role: 'user', text: prompt }])
    setDraft('')
    setFailed(null)
    setPending(prompt)
    input.current?.focus()
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    send(draft)
  }

  function rate(index: number, rating: Rating) {
    const reply = messages[index]?.text
    const prompt = messages[index - 1]?.text
    if (!reply || !prompt || ratings[index]) return

    // Show the choice right away, undo it if saving fails
    setRatings((current) => ({ ...current, [index]: rating }))
    fetch('/feedback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt: prompt.slice(0, 1000), reply: reply.slice(0, 1000), rating }),
    })
      .then((res) => {
        if (!res.ok) throw new Error()
      })
      .catch(() =>
        setRatings((current) => {
          const next = { ...current }
          delete next[index]
          return next
        }),
      )
  }

  function reset() {
    if ('speechSynthesis' in window) window.speechSynthesis.cancel() // stop her mid-sentence
    setMessages([])
    setPending(null)
    setFailed(null)
    setDraft('')
    setRatings({})
    input.current?.focus()
  }

  const pillLabel = online === null ? 'Checking…' : online ? 'Model online' : 'Model offline'
  const shortLabel = online === null ? '…' : online ? 'Online' : 'Offline'

  return (
    <div className="flex h-dvh min-h-[480px] flex-col bg-[radial-gradient(#e4dcdf_0.8px,transparent_0.8px)] bg-[size:18px_18px]">
      <header className="shrink-0 border-b border-line bg-[#fcfafb] pt-[env(safe-area-inset-top)]">
        <div className="mx-auto flex min-h-[72px] max-w-[1176px] items-center justify-between gap-3 px-4 sm:min-h-[96px] sm:px-8">
          <div className="flex min-w-0 items-center gap-3 sm:gap-4">
            <span className="grid size-11 shrink-0 place-items-center rounded-xl bg-accent text-white sm:size-14 sm:rounded-2xl"><Icon name="heartCrack" size={26} /></span>
            <div className="min-w-0">
              <h1 className="text-xl leading-tight font-bold tracking-[-.03em] sm:text-3xl">Anastasia</h1>
              <p className="mt-0.5 truncate font-mono text-[11px] tracking-[.08em] text-muted uppercase sm:text-sm">Your unamused bad relationship bot</p>
            </div>
          </div>
          <span role="status" className={`flex shrink-0 items-center gap-2 rounded-full border px-3 py-1.5 font-mono text-xs font-medium sm:px-4 sm:py-2 sm:text-sm ${online ? 'border-[#cbe5d6] bg-[#eaf7ef] text-[#175a38]' : 'border-[#dedadd] bg-[#f1eff0] text-[#554f53]'}`}>
            <span className={`size-2 rounded-full sm:size-2.5 ${online ? 'bg-[#237b4d]' : 'bg-[#71686e]'}`} />
            <span className="sm:hidden">{shortLabel}</span>
            <span className="hidden sm:inline">{pillLabel}</span>
          </span>
        </div>
      </header>

      <main className="mx-auto flex min-h-0 w-full max-w-[752px] flex-1 flex-col px-3 pt-3 sm:px-4 sm:pt-7 lg:pt-8">
        <section aria-label="Chat session" className="flex min-h-0 flex-1 flex-col rounded-[18px] border border-line bg-[#fffdfe] shadow-[0_10px_40px_-24px_#55354455,0_2px_6px_#5535440a]">
          <div className="flex shrink-0 items-center justify-between gap-2 rounded-t-[18px] border-b border-line bg-[#fcf9fa] px-3 py-1.5 sm:px-5 sm:py-2">
            <div className="flex min-w-0 items-center gap-2.5">
              <span className="hidden size-8 shrink-0 place-items-center rounded-lg border border-line bg-white text-accent min-[380px]:grid"><Icon name="chip" size={16} /></span>
              <div className="min-w-0">
                <p className="font-mono text-xs leading-4 font-medium tracking-[.1em] text-muted uppercase">Active model</p>
                <p className="font-mono text-xs leading-5 font-semibold [overflow-wrap:anywhere] sm:text-sm">{model || 'Connecting…'}</p>
              </div>
            </div>
            <button type="button" onClick={reset} className="flex min-h-11 shrink-0 cursor-pointer items-center gap-1.5 rounded-lg px-2 text-sm font-bold hover:bg-accent-wash sm:px-3"><Icon name="plus" size={16} /> New chat</button>
          </div>

          <div ref={log} className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
            {messages.length === 0 ? (
              <div className="flex min-h-full flex-col px-3.5 sm:px-7"><Welcome onPrompt={send} /></div>
            ) : (
              <div role="log" aria-label="Chat messages" className="flex flex-col gap-5 px-3.5 py-5 sm:px-6 sm:py-6">
                {messages.map((message, index) => (
                  <MessageBubble
                    key={index}
                    {...message}
                    rating={ratings[index]}
                    onRate={message.role === 'model' ? (value) => rate(index, value) : undefined}
                  />
                ))}
                {pending !== null && <div role="status" className="flex items-center gap-2 text-sm text-muted"><span className="grid size-8 place-items-center rounded-lg bg-accent-wash text-accent"><Icon name="heart" size={16} /></span><span className="motion-safe:animate-pulse">Anastasia is sighing…</span></div>}
              </div>
            )}
          </div>

          <div className="shrink-0 rounded-b-[18px] border-t border-line bg-[#fcf9fa] px-3 py-3 sm:px-5 sm:pt-4 sm:pb-3.5">
            {(online === false || failed !== null) && (
              <div className="mb-3 flex flex-wrap items-center gap-x-3 gap-y-1 rounded-xl border border-[#e7afbd] bg-accent-wash px-3 py-2 text-sm text-[#8b1931]">
                <Icon name="alert" />
                <p role="status" className="min-w-[155px] flex-1"><strong>{online ? 'Model is back online.' : "Can’t reach the model server."}</strong> {online ? 'Retry your last message.' : 'Make sure vLLM is running. Checking again shortly.'}</p>
                {failed !== null && online && <button type="button" onClick={() => { setPending(failed); setFailed(null); input.current?.focus() }} className="min-h-11 cursor-pointer rounded-lg px-2 font-bold underline">Retry</button>}
              </div>
            )}
            <form onSubmit={submit} className="flex items-end gap-2 rounded-xl border border-[#ded4d8] bg-white p-1.5 shadow-[0_1px_2px_#5535440a] focus-within:border-accent">
              <textarea ref={input} rows={1} value={draft} onChange={(event) => setDraft(event.target.value)} onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                  event.preventDefault()
                  event.currentTarget.form?.requestSubmit()
                }
              }} aria-label="Message Anastasia" placeholder="Tell Anastasia your problems…" className="min-h-11 max-h-28 min-w-0 flex-1 resize-none [field-sizing:content] rounded-md px-2.5 py-[11px] text-base leading-[22px] placeholder:text-muted sm:px-3 sm:text-[15px]" />
              <button type="submit" disabled={pending !== null} className="flex min-h-11 shrink-0 cursor-pointer items-center gap-2 rounded-lg bg-accent px-3 text-sm font-bold text-white transition-colors hover:bg-[#971830] disabled:cursor-wait disabled:bg-[#784353] sm:px-4">Send <Icon name="send" size={15} /></button>
            </form>
            <p className="mt-2.5 hidden items-center gap-1.5 font-mono text-xs text-muted sm:flex"><kbd className="rounded border border-line bg-white px-1">Enter</kbd> to send <span aria-hidden="true" className="px-0.5">·</span> <kbd className="rounded border border-line bg-white px-1">Shift + Enter</kbd> for a new line</p>
          </div>
        </section>

        <footer className="flex shrink-0 flex-wrap items-center justify-between gap-x-3 gap-y-0.5 pt-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] font-mono text-xs text-muted sm:py-4">
          <span className="flex items-center gap-1.5"><Icon name="layers" size={14} /> vLLM <span aria-hidden="true">/</span> FastAPI <span aria-hidden="true">/</span> Podman</span>
          <span className="tracking-[.07em] uppercase">Terrible advice. Do not follow.</span>
        </footer>
      </main>
    </div>
  )
}