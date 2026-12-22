import { useEffect, useRef, useState } from 'react'

const SIZE = 128
const MIN_CYCLE_HZ = 1
const MAX_CYCLE_HZ = 60
const DIRECTION_NAMES = ['北', '東北', '東', '東南', '南', '西南', '西', '西北']

type Analysis = {
  spectrum: Float32Array
  binaryPixels: Uint8Array
  threshold: number
  waveform: Float32Array
  directions: number[]
  highFrequency: number
  anisotropy: number
  edgeDensity: number
}

type ActiveSound = {
  context: AudioContext
  master: GainNode
  sources: AudioScheduledSourceNode[]
}

function stopAudio(sound: ActiveSound) {
  const now = sound.context.currentTime
  sound.master.gain.cancelScheduledValues(now)
  sound.master.gain.setValueAtTime(0, now)
  sound.sources.forEach((source) => source.stop(now))
  void sound.context.close()
}

function fft(real: Float64Array, imaginary: Float64Array) {
  const length = real.length
  let j = 0

  for (let i = 1; i < length; i += 1) {
    let bit = length >> 1
    while (j & bit) {
      j ^= bit
      bit >>= 1
    }
    j ^= bit
    if (i < j) {
      ;[real[i], real[j]] = [real[j], real[i]]
      ;[imaginary[i], imaginary[j]] = [imaginary[j], imaginary[i]]
    }
  }

  for (let block = 2; block <= length; block *= 2) {
    const angle = (-2 * Math.PI) / block
    const stepReal = Math.cos(angle)
    const stepImaginary = Math.sin(angle)
    const half = block / 2

    for (let start = 0; start < length; start += block) {
      let weightReal = 1
      let weightImaginary = 0
      for (let offset = 0; offset < half; offset += 1) {
        const even = start + offset
        const odd = even + half
        const productReal =
          weightReal * real[odd] - weightImaginary * imaginary[odd]
        const productImaginary =
          weightReal * imaginary[odd] + weightImaginary * real[odd]
        real[odd] = real[even] - productReal
        imaginary[odd] = imaginary[even] - productImaginary
        real[even] += productReal
        imaginary[even] += productImaginary

        const nextReal = weightReal * stepReal - weightImaginary * stepImaginary
        weightImaginary =
          weightReal * stepImaginary + weightImaginary * stepReal
        weightReal = nextReal
      }
    }
  }
}

function frequencyFromEdgeDensity(edgeDensity: number) {
  const normalized = Math.log1p(edgeDensity * 100) / Math.log1p(100)
  return Math.round(
    MIN_CYCLE_HZ + normalized * (MAX_CYCLE_HZ - MIN_CYCLE_HZ),
  )
}

function createSoundWave(
  context: AudioContext,
  cycle: Float32Array,
  frequencyHz: number,
) {
  const cycleReal = Float64Array.from(cycle)
  const cycleImaginary = new Float64Array(cycle.length)
  fft(cycleReal, cycleImaginary)

  const harmonicCount = Math.min(
    Math.floor(context.sampleRate / (2 * frequencyHz)),
    cycle.length / 2 - 1,
  )
  const real = new Float32Array(harmonicCount + 1)
  const imaginary = new Float32Array(harmonicCount + 1)
  const scale = 2 / cycle.length
  for (let harmonic = 1; harmonic <= harmonicCount; harmonic += 1) {
    real[harmonic] = cycleReal[harmonic] * scale
    imaginary[harmonic] = -cycleImaginary[harmonic] * scale
  }
  return context.createPeriodicWave(real, imaginary)
}

function findOtsuThreshold(luminance: Float64Array) {
  const histogram = new Uint32Array(256)
  let totalLuminance = 0
  for (const value of luminance) {
    const level = Math.round(value)
    histogram[level] += 1
    totalLuminance += level
  }

  let backgroundWeight = 0
  let backgroundLuminance = 0
  let maximumVariance = -1
  let threshold = 127
  for (let level = 0; level < histogram.length; level += 1) {
    backgroundWeight += histogram[level]
    if (backgroundWeight === 0) continue
    const foregroundWeight = luminance.length - backgroundWeight
    if (foregroundWeight === 0) break

    backgroundLuminance += level * histogram[level]
    const backgroundMean = backgroundLuminance / backgroundWeight
    const foregroundMean =
      (totalLuminance - backgroundLuminance) / foregroundWeight
    const betweenClassVariance =
      backgroundWeight *
      foregroundWeight *
      (backgroundMean - foregroundMean) ** 2
    if (betweenClassVariance > maximumVariance) {
      maximumVariance = betweenClassVariance
      threshold = level
    }
  }
  return threshold
}

function drawBinaryPreview(canvas: HTMLCanvasElement, pixels: Uint8Array) {
  const context = canvas.getContext('2d')
  if (!context) return
  const image = context.createImageData(SIZE, SIZE)
  for (let i = 0; i < pixels.length; i += 1) {
    const offset = i * 4
    const ink = pixels[i] === 1
    image.data[offset] = ink ? 45 : 246
    image.data[offset + 1] = ink ? 105 : 244
    image.data[offset + 2] = ink ? 255 : 237
    image.data[offset + 3] = 255
  }
  context.putImageData(image, 0, 0)
}

function analyzeImage(image: HTMLImageElement): Analysis {
  const workCanvas = document.createElement('canvas')
  workCanvas.width = SIZE
  workCanvas.height = SIZE
  const context = workCanvas.getContext('2d', { willReadFrequently: true })
  if (!context) throw new Error('無法建立影像分析畫布。')

  const scale = Math.max(SIZE / image.naturalWidth, SIZE / image.naturalHeight)
  const width = image.naturalWidth * scale
  const height = image.naturalHeight * scale
  context.drawImage(image, (SIZE - width) / 2, (SIZE - height) / 2, width, height)

  const pixels = context.getImageData(0, 0, SIZE, SIZE).data
  const luminance = new Float64Array(SIZE * SIZE)
  for (let i = 0; i < luminance.length; i += 1) {
    const offset = i * 4
    luminance[i] =
      0.2126 * pixels[offset] +
      0.7152 * pixels[offset + 1] +
      0.0722 * pixels[offset + 2]
  }

  const threshold = findOtsuThreshold(luminance)
  const binaryPixels = new Uint8Array(SIZE * SIZE)
  let binaryMean = 0
  for (let i = 0; i < luminance.length; i += 1) {
    binaryPixels[i] = luminance[i] <= threshold ? 1 : 0
    binaryMean += binaryPixels[i]
  }
  binaryMean /= binaryPixels.length

  const scanPixels = new Uint8Array(SIZE * SIZE)
  for (let y = 0; y < SIZE; y += 1) {
    for (let scanX = 0; scanX < SIZE; scanX += 1) {
      const sourceX = y % 2 === 0 ? scanX : SIZE - 1 - scanX
      scanPixels[y * SIZE + scanX] = binaryPixels[y * SIZE + sourceX]
    }
  }
  const pixelWaveform = new Float32Array(SIZE * SIZE)
  let edgeCount = 0
  for (let i = 0; i < scanPixels.length; i += 1) {
    const previous = scanPixels[i === 0 ? scanPixels.length - 1 : i - 1]
    const difference = scanPixels[i] - previous
    pixelWaveform[i] = difference
    if (difference !== 0) edgeCount += 1
  }
  for (let i = 0; i < SIZE; i += 1) {
    const edgeFade = 0.5 - 0.5 * Math.cos((Math.PI * i) / (SIZE - 1))
    pixelWaveform[i] *= edgeFade
    pixelWaveform[pixelWaveform.length - 1 - i] *= edgeFade
  }

  const real = new Float64Array(SIZE * SIZE)
  const imaginary = new Float64Array(SIZE * SIZE)
  for (let y = 0; y < SIZE; y += 1) {
    const windowY = 0.5 * (1 - Math.cos((2 * Math.PI * y) / (SIZE - 1)))
    for (let x = 0; x < SIZE; x += 1) {
      const windowX = 0.5 * (1 - Math.cos((2 * Math.PI * x) / (SIZE - 1)))
      const index = y * SIZE + x
      real[index] = (binaryPixels[index] - binaryMean) * windowX * windowY
    }
  }

  for (let y = 0; y < SIZE; y += 1) {
    const rowReal = real.slice(y * SIZE, (y + 1) * SIZE)
    const rowImaginary = imaginary.slice(y * SIZE, (y + 1) * SIZE)
    fft(rowReal, rowImaginary)
    real.set(rowReal, y * SIZE)
    imaginary.set(rowImaginary, y * SIZE)
  }
  for (let x = 0; x < SIZE; x += 1) {
    const columnReal = new Float64Array(SIZE)
    const columnImaginary = new Float64Array(SIZE)
    for (let y = 0; y < SIZE; y += 1) {
      columnReal[y] = real[y * SIZE + x]
      columnImaginary[y] = imaginary[y * SIZE + x]
    }
    fft(columnReal, columnImaginary)
    for (let y = 0; y < SIZE; y += 1) {
      real[y * SIZE + x] = columnReal[y]
      imaginary[y * SIZE + x] = columnImaginary[y]
    }
  }

  const shifted = new Float32Array(SIZE * SIZE)
  let maximum = 0
  for (let y = 0; y < SIZE; y += 1) {
    for (let x = 0; x < SIZE; x += 1) {
      const source = y * SIZE + x
      const centeredX = (x + SIZE / 2) % SIZE
      const centeredY = (y + SIZE / 2) % SIZE
      const value = Math.log1p(Math.hypot(real[source], imaginary[source]))
      shifted[centeredY * SIZE + centeredX] = value
      maximum = Math.max(maximum, value)
    }
  }
  if (maximum > 0) {
    for (let i = 0; i < shifted.length; i += 1) shifted[i] /= maximum
  }

  const directionTotals = new Float64Array(8)
  const directionCounts = new Uint32Array(8)
  let allEnergy = 0
  let highEnergy = 0
  let horizontalEnergy = 0
  let verticalEnergy = 0

  for (let y = 0; y < SIZE; y += 1) {
    for (let x = 0; x < SIZE; x += 1) {
      const dx = x - SIZE / 2
      const dy = y - SIZE / 2
      const radius = Math.hypot(dx, dy) / (SIZE / 2)
      if (radius < 0.025 || radius >= 0.98) continue
      const value = shifted[y * SIZE + x]
      allEnergy += value
      if (radius > 0.58) highEnergy += value
      if (Math.abs(dy) < 3) horizontalEnergy += value
      if (Math.abs(dx) < 3) verticalEnergy += value

      const angle = (Math.atan2(dx, -dy) + Math.PI * 2) % (Math.PI * 2)
      const direction = Math.round(angle / (Math.PI / 4)) % 8
      directionTotals[direction] += value
      directionCounts[direction] += 1
    }
  }

  const directionEnergies = Array.from(directionTotals, (value, index) =>
    directionCounts[index] ? value / directionCounts[index] : 0,
  )
  const minimumDirection = Math.min(...directionEnergies)
  const maximumDirection = Math.max(...directionEnergies)
  const directionRange = maximumDirection - minimumDirection
  const directions =
    directionRange < Math.max(maximumDirection * 0.04, 0.000001)
      ? Array(8).fill(0.5)
      : directionEnergies.map((value) =>
          Math.pow((value - minimumDirection) / directionRange, 0.75),
        )

  const edgeDensity = edgeCount / pixelWaveform.length
  return {
    spectrum: shifted,
    binaryPixels,
    threshold,
    waveform: pixelWaveform,
    directions,
    highFrequency: allEnergy ? highEnergy / allEnergy : 0,
    anisotropy:
      (Math.abs(horizontalEnergy - verticalEnergy) /
        Math.max(horizontalEnergy + verticalEnergy, 0.0001)) *
      100,
    edgeDensity,
  }
}

function spectrumColor(value: number) {
  const lightness = 8 + Math.pow(value, 0.72) * 70
  const hue = 202 + (1 - value) * 40
  return `hsl(${hue} 76% ${lightness}%)`
}

function drawSpectrum(canvas: HTMLCanvasElement, values: Float32Array) {
  const context = canvas.getContext('2d')
  if (!context) return
  const cell = canvas.width / SIZE
  for (let y = 0; y < SIZE; y += 1) {
    for (let x = 0; x < SIZE; x += 1) {
      context.fillStyle = spectrumColor(values[y * SIZE + x])
      context.fillRect(x * cell, y * cell, cell + 1, cell + 1)
    }
  }

  const center = canvas.width / 2
  context.save()
  context.strokeStyle = 'rgba(255,255,255,.36)'
  context.lineWidth = 1
  context.setLineDash([4, 6])
  for (const fraction of [0.2, 0.4, 0.6, 0.8]) {
    context.beginPath()
    context.arc(center, center, center * fraction, 0, Math.PI * 2)
    context.stroke()
  }
  context.setLineDash([])
  context.strokeStyle = 'rgba(255,255,255,.25)'
  context.beginPath()
  context.moveTo(center, 0)
  context.lineTo(center, canvas.height)
  context.moveTo(0, center)
  context.lineTo(canvas.width, center)
  context.stroke()
  context.restore()
}

function App() {
  const [imageSource, setImageSource] = useState('/demo-room.svg')
  const [fileName, setFileName] = useState('午後的客廳')
  const [analysis, setAnalysis] = useState<Analysis | null>(null)
  const [isPlaying, setIsPlaying] = useState(false)
  const [isAboutOpen, setIsAboutOpen] = useState(false)
  const [error, setError] = useState('')
  const inputRef = useRef<HTMLInputElement>(null)
  const binaryCanvasRef = useRef<HTMLCanvasElement>(null)
  const spectrumCanvasRef = useRef<HTMLCanvasElement>(null)
  const soundRef = useRef<ActiveSound | null>(null)
  const aboutButtonRef = useRef<HTMLButtonElement>(null)
  const closeAboutButtonRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    const image = new Image()
    image.onload = () => {
      try {
        setAnalysis(analyzeImage(image))
        setError('')
      } catch (caught) {
        setError(caught instanceof Error ? caught.message : '影像分析失敗。')
      }
    }
    image.onerror = () => setError('無法讀取這張影像，請換一張圖片再試。')
    image.src = imageSource
    return () => {
      image.onload = null
      image.onerror = null
    }
  }, [imageSource])

  useEffect(() => {
    if (!analysis) return
    if (binaryCanvasRef.current) {
      drawBinaryPreview(binaryCanvasRef.current, analysis.binaryPixels)
    }
    if (spectrumCanvasRef.current) {
      drawSpectrum(spectrumCanvasRef.current, analysis.spectrum)
    }
  }, [analysis])

  useEffect(() => {
    if (!isAboutOpen) return

    const previousOverflow = document.body.style.overflow
    const previousFocus = document.activeElement
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setIsAboutOpen(false)
        return
      }
      if (event.key !== 'Tab') return

      const drawer = closeAboutButtonRef.current?.closest('.about-drawer')
      const focusable = drawer?.querySelectorAll<HTMLElement>(
        'button:not([disabled]), [href], [tabindex]:not([tabindex="-1"])',
      )
      if (!focusable?.length) return

      const first = focusable[0]
      const last = focusable[focusable.length - 1]
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault()
        last.focus()
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault()
        first.focus()
      }
    }

    document.body.style.overflow = 'hidden'
    document.addEventListener('keydown', handleKeyDown)
    closeAboutButtonRef.current?.focus()

    return () => {
      document.body.style.overflow = previousOverflow
      document.removeEventListener('keydown', handleKeyDown)
      if (previousFocus instanceof HTMLElement) previousFocus.focus()
    }
  }, [isAboutOpen])

  useEffect(
    () => () => {
      const sound = soundRef.current
      if (sound) {
        soundRef.current = null
        stopAudio(sound)
      }
      if (imageSource.startsWith('blob:')) URL.revokeObjectURL(imageSource)
    },
    [imageSource],
  )

  function loadFile(file?: File) {
    if (!file) return
    if (!file.type.startsWith('image/')) {
      setError('請選擇 JPG、PNG 或其他圖片格式。')
      return
    }
    if (file.size > 15 * 1024 * 1024) {
      setError('圖片大小需小於 15 MB。')
      return
    }
    if (soundRef.current) {
      const sound = soundRef.current
      soundRef.current = null
      stopAudio(sound)
      setIsPlaying(false)
    }
    setError('')
    setAnalysis(null)
    setFileName(file.name.replace(/\.[^.]+$/, ''))
    setImageSource(URL.createObjectURL(file))
  }

  async function toggleSound() {
    if (soundRef.current) {
      const sound = soundRef.current
      soundRef.current = null
      stopAudio(sound)
      setIsPlaying(false)
      return
    }
    if (!analysis) return

    try {
      const frequencyHz = frequencyFromEdgeDensity(analysis.edgeDensity)
      const context = new AudioContext()
      await context.resume()
      const master = context.createGain()
      master.gain.value = 0
      master.connect(context.destination)

      const source = context.createOscillator()
      source.setPeriodicWave(
        createSoundWave(context, analysis.waveform, frequencyHz),
      )
      source.frequency.value = frequencyHz
      source.connect(master)
      source.start()

      master.gain.setTargetAtTime(0.2, context.currentTime, 0.04)
      soundRef.current = { context, master, sources: [source] }
      setIsPlaying(true)
    } catch (caught) {
      setError(
        caught instanceof Error
          ? `無法啟動音訊：${caught.message}`
          : '無法啟動音訊，請確認瀏覽器允許播放聲音。',
      )
    }
  }

  function exportCard() {
    const visibleSpectrum = spectrumCanvasRef.current
    const binaryPreview = binaryCanvasRef.current
    if (!visibleSpectrum || !binaryPreview || !analysis) return

    const canvas = document.createElement('canvas')
    canvas.width = 1440
    canvas.height = 1000
    const context = canvas.getContext('2d')
    if (!context) {
      setError('無法建立匯出圖卡。')
      return
    }
    context.fillStyle = '#f5f2eb'
    context.fillRect(0, 0, canvas.width, canvas.height)
    context.fillStyle = '#74877a'
    context.font = '600 20px Arial, sans-serif'
    context.fillText('ROOM TONE ATLAS  /  空間聲紋', 76, 80)
    context.fillStyle = '#292c29'
    context.font = '600 58px Arial, sans-serif'
    context.fillText(fileName.slice(0, 22), 76, 160)

    context.save()
    context.beginPath()
    context.roundRect(76, 220, 560, 560, 16)
    context.clip()
    context.drawImage(binaryPreview, 76, 220, 560, 560)
    context.restore()

    context.save()
    context.beginPath()
    context.roundRect(680, 220, 560, 560, 16)
    context.clip()
    context.drawImage(visibleSpectrum, 680, 220, 560, 560)
    context.restore()
    context.fillStyle = '#78877a'
    context.font = '20px Arial, sans-serif'
    context.fillText('01  藍色二值影像 / OTSU', 76, 820)
    context.fillText('02  置中後的 2D FFT 頻譜', 680, 820)
    context.fillStyle = '#292c29'
    context.font = '24px Arial, sans-serif'
    context.fillText(
      `OTSU 閾值 ${analysis.threshold}　·　邊緣脈衝 ${Math.round(analysis.edgeDensity * 100)}%　·　基音 ${frequencyFromEdgeDensity(analysis.edgeDensity)} Hz　·　方向偏斜 ${Math.round(analysis.anisotropy)}%`,
      76,
      890,
    )
    context.fillStyle = '#88877f'
    context.font = '16px Arial, sans-serif'
    context.fillText(
      '頻譜呈現影像線條與紋理；結果受取景、光線與影像處理影響，並非風水或空間診斷。',
      76,
      935,
    )

    canvas.toBlob((blob) => {
      if (!blob) {
        setError('圖卡匯出失敗，請再試一次。')
        return
      }
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.download = `${fileName || 'room-tone'}-聲紋.png`
      link.click()
      window.setTimeout(() => URL.revokeObjectURL(url), 1000)
    }, 'image/png')
  }

  const strongestDirection = analysis
    ? DIRECTION_NAMES[analysis.directions.indexOf(Math.max(...analysis.directions))]
    : '—'
  const textureLabel = analysis
    ? analysis.highFrequency > 0.42
      ? '紋理豐富'
      : analysis.highFrequency > 0.27
        ? '明暗交錯'
        : '輪廓舒展'
    : '等待取樣'
  const cycleFrequencyHz = analysis
    ? frequencyFromEdgeDensity(analysis.edgeDensity)
    : MIN_CYCLE_HZ

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="#" aria-label="空間聲紋首頁">
          <span className="brand-mark" aria-hidden="true">
            <i />
            <i />
            <i />
            <i />
          </span>
          <span>空間聲紋 <small>ROOM TONE ATLAS</small></span>
        </a>
        <div className="topbar-right">
          <span className="local-badge"><span /> 僅在你的瀏覽器運算</span>
          <button
            ref={aboutButtonRef}
            className="about-link"
            type="button"
            aria-haspopup="dialog"
            aria-expanded={isAboutOpen}
            onClick={() => setIsAboutOpen(true)}
          >
            關於這個實驗 <span>↗</span>
          </button>
        </div>
      </header>

      <section className="intro">
        <div className="intro-copy">
          <div className="eyebrow"><span>影像 × 聲音 × 空間</span><span className="eyebrow-rule" /></div>
          <h1>每個空間，<br /><em>都有自己的聲紋。</em></h1>
          <p>上傳一張房間的照片。讓幾何、光影與紋理，轉譯成一段只屬於此刻的聲音。</p>
        </div>
        <div className="intro-aside">
          <span className="index-number">01—03</span>
          <span>從取景開始<br />聽見空間的另一面</span>
          <svg viewBox="0 0 94 94" aria-hidden="true">
            <circle cx="47" cy="47" r="37" />
            <circle cx="47" cy="47" r="24" />
            <circle cx="47" cy="47" r="10" />
            <path d="M47 3v88M3 47h88M16 16l62 62M78 16 16 78" />
            <circle className="compass-dot" cx="47" cy="10" r="3" />
          </svg>
        </div>
      </section>

      <section className="workspace" aria-label="空間聲紋分析工作區">
        <article className="panel photo-panel">
          <div className="panel-heading">
            <span className="step">01</span>
            <div><h2>選一個空間</h2><p>IMAGE INPUT</p></div>
            <span className="panel-menu">•••</span>
          </div>
          <div
            className="photo-frame"
            onDragOver={(event) => event.preventDefault()}
            onDrop={(event) => {
              event.preventDefault()
              loadFile(event.dataTransfer.files[0])
            }}
          >
            <canvas
              ref={binaryCanvasRef}
              className="binary-preview"
              width={SIZE}
              height={SIZE}
              role="img"
              aria-label={`${fileName}的藍色二值化影像`}
            />
            <div className="photo-overlay">
              <span className="frame-corner top-left" />
              <span className="frame-corner top-right" />
              <span className="frame-corner bottom-left" />
              <span className="frame-corner bottom-right" />
              <span className="photo-caption"><span className="live-dot" /> 藍色二值像素 · OTSU</span>
              <button
                type="button"
                className="replace-button"
                onClick={() => inputRef.current?.click()}
                aria-label="更換空間照片"
              >
                ↗
              </button>
            </div>
          </div>
          <input
            ref={inputRef}
            className="visually-hidden"
            type="file"
            accept="image/*"
            aria-hidden="true"
            tabIndex={-1}
            onChange={(event) => loadFile(event.target.files?.[0])}
          />
          <button className="upload-button" type="button" onClick={() => inputRef.current?.click()}>
            <span className="upload-icon">↑</span>
            <span>換一張照片 <small>JPG、PNG · 最大 15 MB</small></span>
            <span className="button-arrow">↗</span>
          </button>
          <div className="image-meta">
            <span className="meta-label">目前取樣</span>
            <span className="meta-value" title={fileName}>{fileName}</span>
            <span className="meta-suffix">
              128 × 128 · OTSU {analysis ? analysis.threshold : '—'}
            </span>
          </div>
          <div className="privacy-note"><span>◉</span> 影像不會上傳，分析完全在本機進行。</div>
        </article>

        <article className="panel spectrum-panel">
          <div className="panel-heading">
            <span className="step">02</span>
            <div><h2>讀取空間頻譜</h2><p>FREQUENCY COMPASS</p></div>
            <span className="live-state"><i /> {analysis ? 'ANALYSED' : 'READING'}</span>
          </div>
          <div className="spectrum-stage">
            <span className="axis-label axis-n">北</span>
            <span className="axis-label axis-e">東</span>
            <span className="axis-label axis-s">南</span>
            <span className="axis-label axis-w">西</span>
            <div className="spectrum-wrap">
              <canvas ref={spectrumCanvasRef} width={512} height={512} aria-label="影像的二維快速傅立葉頻譜" />
              {!analysis && <div className="spectrum-loading">正在分析你的空間…</div>}
            </div>
            <span className="spectrum-caption">空間頻率由中心向外遞增</span>
          </div>
          <div className="frequency-scale">
            <span>低頻 / 大尺度結構</span><span className="scale-line"><i /></span><span>高頻 / 細節紋理</span>
          </div>
          <div className="direction-readout">
            <div className="direction-head"><span>方向能量分布</span><span>POLARITY</span></div>
            <div className="direction-bars">
              {(analysis?.directions ?? Array(8).fill(0)).map((value, index) => (
                <div className="direction-item" key={DIRECTION_NAMES[index]}>
                  <span>{DIRECTION_NAMES[index]}</span>
                  <div className="direction-track"><i style={{ width: `${analysis ? Math.max(8, value * 100) : 0}%` }} /></div>
                </div>
              ))}
            </div>
            <p className="direction-footnote">頻譜的方向代表影像線條朝向，不等同房間方位。</p>
          </div>
        </article>

        <article className="panel sound-panel">
          <div className="panel-heading">
            <span className="step">03</span>
            <div><h2>聽見空間的形狀</h2><p>SOUND PORTRAIT</p></div>
          </div>
          <div className="portrait-card">
            <div className="portrait-top">
              <span>聲音處方箋 <small>NO. 001</small></span>
              <span className="portrait-stamp">RT</span>
            </div>
            <div className="portrait-title">{textureLabel}</div>
            <div className="portrait-subtitle">
              {analysis ? `A ROOM IN ${strongestDirection} · EDGE TRACE` : 'ANALYSING SPECTRUM'}
            </div>
            <div className="waveform" aria-hidden="true">
              <span />
              {Array.from({ length: 37 }, (_, index) => {
                const waveform = analysis?.waveform
                const start = waveform
                  ? Math.floor((index * waveform.length) / 37)
                  : 0
                const end = waveform
                  ? Math.floor(((index + 1) * waveform.length) / 37)
                  : 0
                let sample = 0
                if (waveform) {
                  for (let i = start; i < end; i += 1) {
                    sample = Math.max(sample, Math.abs(waveform[i]))
                  }
                }
                return (
                  <i
                    key={index}
                    style={{ height: `${Math.max(8, 8 + Math.abs(sample) * 68)}%` }}
                  />
                )
              })}
              <span />
            </div>
            <div className="wave-meta">
              <span>BINARY DELTA / ONE CYCLE</span>
              <span>{analysis ? `LOOP @ ${cycleFrequencyHz} HZ` : '—'}</span>
            </div>
            <div className="sound-stats">
              <div><span>高頻紋理</span><strong>{analysis ? `${Math.round(analysis.highFrequency * 100)}%` : '—'}</strong></div>
              <div><span>方向偏斜</span><strong>{analysis ? `${Math.round(analysis.anisotropy)}%` : '—'}</strong></div>
              <div><span>邊緣脈衝</span><strong>{analysis ? `${Math.round(analysis.edgeDensity * 100)}%` : '—'}</strong></div>
            </div>
          </div>
          <button
            type="button"
            className={`play-button${isPlaying ? ' is-playing' : ''}`}
            onClick={() => void toggleSound()}
            disabled={!analysis || analysis.edgeDensity === 0}
          >
            <span className="play-icon">{isPlaying ? 'Ⅱ' : '▶'}</span>
            <span>{isPlaying ? '停止聆聽' : '播放空間聲紋'}<small>{isPlaying ? `${cycleFrequencyHz} Hz 週期音色循環` : '快速循環像素差值波形'}</small></span>
            <span className="button-arrow">{isPlaying ? '■' : '↗'}</span>
          </button>
          <button className="export-button" type="button" onClick={exportCard} disabled={!analysis}>
            匯出聲紋圖卡 <span>↓</span>
          </button>
        </article>
      </section>

      {error && <div className="error-message" role="alert">{error}<button onClick={() => setError('')} aria-label="關閉錯誤訊息">×</button></div>}

      <footer className="page-footer" id="about">
        <div className="footer-note"><span className="footer-mark">✳</span><span>這不是風水診斷，而是一場關於「觀看如何改變空間」的聲音實驗。</span></div>
        <div className="footer-process"><span>影像：灰階 → 藍色二值 → 2D FFT</span><i>·</i><span>聲音：像素差值 → {MIN_CYCLE_HZ}–{MAX_CYCLE_HZ} Hz 週期諧波</span></div>
        <span className="footer-year">LOCAL EXPERIMENT · 2026</span>
      </footer>

      {isAboutOpen && (
        <div
          className="about-overlay"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) setIsAboutOpen(false)
          }}
        >
          <aside
            className="about-drawer"
            role="dialog"
            aria-modal="true"
            aria-labelledby="about-title"
          >
            <div className="drawer-topline">
              <span>ROOM TONE ATLAS <i> / </i> FIELD NOTES 01</span>
              <button
                ref={closeAboutButtonRef}
                className="drawer-close"
                type="button"
                aria-label="關閉實驗說明"
                onClick={() => setIsAboutOpen(false)}
              >
                ×
              </button>
            </div>
            <div className="drawer-intro">
              <span className="drawer-kicker">影像如何變成聲音？</span>
              <h2 id="about-title">把空間，<br /><em>拆解成頻率。</em></h2>
              <p>這個實驗不判斷空間好壞，而是把照片中的尺度、方向與紋理，轉成可以看見、也可以聽見的資料。</p>
            </div>

            <section className="math-step">
              <div className="math-step-heading"><span>01</span><h3>把影像二值化</h3></div>
              <p>照片裁切並縮放為 128 × 128 像素，再以加權平均轉成灰階。Otsu 方法從亮度直方圖自動找門檻，暗像素標成藍色，亮像素保留淺色。</p>
              <div className="equation">Y = 0.2126R + 0.7152G + 0.0722B</div>
              <div className="equation">B(x,y) = 1 if Y(x,y) ≤ Otsu threshold; otherwise 0</div>
            </section>

            <section className="math-step">
              <div className="math-step-heading"><span>02</span><h3>讀出二維頻譜</h3></div>
              <p>對二值遮罩移除平均亮度、乘上二維 Hann 窗，再做 2D FFT。中心代表大尺度變化，離中心越遠代表越細的紋理；對數壓縮後顯示在頻譜羅盤。</p>
              <div className="equation">S(u,v) = log(1 + | FFT₂D((B − μ) · w) |)</div>
            </section>

            <section className="math-step">
              <div className="math-step-heading"><span>03</span><h3>掃描像素差值成音</h3></div>
              <p>每列交替方向掃描二值像素，逐點計算現在與前一點的明暗差；由淺轉藍與由藍轉淺形成正、負脈衝，平坦區域則是靜音。</p>
              <div className="equation">d[n] = B[n] − B[n − 1] ∈ {`{−1, 0, +1}`}</div>
              <p>以蛇形掃描中相鄰明暗變化比例決定基音：邊緣越密，頻率越高。將 16,384 個差值樣本視為一個完整週期，轉成包含多個諧波的自訂週期波，範圍限制在 {MIN_CYCLE_HZ}–{MAX_CYCLE_HZ} Hz。</p>
              <div className="equation">ρ = 邊緣數 / 16,384　·　f₀ = 1 + 139 × ln(1 + 100ρ) / ln(101) Hz</div>
              <div className="equation">w(φ) = Σ [aₖ cos(kφ) + bₖ sin(kφ)]　·　f₀ ∈ [{MIN_CYCLE_HZ}, {MAX_CYCLE_HZ}] Hz</div>
              <p>只保留瀏覽器取樣率 Nyquist 頻率以下的諧波，避免混疊；週期首尾做短淡化以減少接縫爆音。頻譜羅盤用 2D FFT，聲音則來自像素差值的週期諧波。</p>
            </section>

            <div className="drawer-caveat">
              <span>讀圖提醒</span>
              <p>實數影像的 FFT 幅度具有中心對稱，頻譜方向描述的是影像線條朝向，不是房間方位。光線、取景與壓縮也都會改變結果；這是一件聲音實驗，不是風水或空間診斷。</p>
            </div>
            <div className="drawer-footer"><span>ALL PROCESSING HAPPENS LOCALLY</span><span>128² / 2D FFT</span></div>
          </aside>
        </div>
      )}
    </main>
  )
}

export default App
