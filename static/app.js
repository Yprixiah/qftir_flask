document.addEventListener("DOMContentLoaded", () => {
  let overlapBar = null;
  let mixBar = null;

  let lastRatioSweep = null;
  let lastNoiseSweep = null;

  const ratioEl = document.getElementById("ratio");
  const ratioValEl = document.getElementById("ratioVal");
  ratioValEl.textContent = Number(ratioEl.value).toFixed(2);
  ratioEl.addEventListener("input", (e) => {
    ratioValEl.textContent = Number(e.target.value).toFixed(2);
  });

  function setStatus(msg) {
    document.getElementById("status").textContent = msg;
  }

  function setMainTitle(text, info="") {
    document.getElementById("mainTitle").textContent = text;
    document.getElementById("mainInfo").textContent = info;
  }

  function renderBar(canvasId, chartRef, labels, values, title, yMax=null) {
    const ctx = document.getElementById(canvasId);
    if (chartRef) chartRef.destroy();

    return new Chart(ctx, {
      type: "bar",
      data: { labels, datasets: [{ label: title, data: values, borderWidth: 1 }] },
      options: {
        responsive: false,
        plugins: { legend: { display: false }, title: { display: true, text: title } },
        scales: {
          x: { ticks: { autoSkip: false } },
          y: { beginAtZero: true, suggestedMax: (yMax !== null ? yMax : undefined) }
        }
      }
    });
  }

  function renderPlotly(traces, title, xTitle, yTitle) {
    const layout = {
      title: { text: title },
      width: 980,
      height: 420,
      margin: { l: 70, r: 20, t: 50, b: 60 },
      xaxis: { title: xTitle },
      yaxis: { title: yTitle, rangemode: "tozero" },
      legend: {
        orientation: "h",
        yanchor: "bottom",
        y: 1.02,
        xanchor: "left",
        x: 0
      },
      hovermode: "closest"
    };

    const config = {
      responsive: false,
      displaylogo: false,
      modeBarButtonsToRemove: ["select2d", "lasso2d"]
    };

    Plotly.react("mainPlot", traces, layout, config);
  }

  function downloadCSV(text, filename) {
    const blob = new Blob([text], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  function ratioSweepCSV(d) {
    const header = ["r","nnls_A_state","ridge_A_state","nnls_A_raw","ridge_A_raw","overlap_A","overlap_B","winner"].join(",");
    const rows = d.r.map((r,i) => [
      r.toFixed(6),
      d.nnls_A_state[i].toFixed(6),
      d.ridge_A_state[i].toFixed(6),
      d.nnls_A_raw[i].toFixed(6),
      d.ridge_A_raw[i].toFixed(6),
      d.overlap_A[i].toFixed(6),
      d.overlap_B[i].toFixed(6),
      `"${d.winner[i]}"`
    ].join(","));
    return [header].concat(rows).join("\n");
  }

  function noiseSweepCSV(d) {
    const header = ["noise","mae_nnls_state","mae_ridge_state","mae_nnls_raw","mae_ridge_raw","molA","molB","true_ratio","std","drift","trials"].join(",");
    const rows = d.noise.map((n,i) => [
      n.toFixed(6),
      d.mae_nnls_state[i].toFixed(6),
      d.mae_ridge_state[i].toFixed(6),
      d.mae_nnls_raw[i].toFixed(6),
      d.mae_ridge_raw[i].toFixed(6),
      `"${d.molA}"`,
      `"${d.molB}"`,
      Number(d.ratio).toFixed(6),
      Number(d.params.std).toFixed(6),
      Number(d.params.drift).toFixed(6),
      Number(d.trials)
    ].join(","));
    return [header].concat(rows).join("\n");
  }

  function setResults(text) {
    document.getElementById("resultsOut").textContent = text;
  }

  async function refreshClassifierStatus() {
    try {
      const res = await fetch("/api/clf_status");
      const d = await res.json();
      const el = document.getElementById("clfStatusText");

      if (d.trained) {
        el.textContent = `Classifier status: trained (samples/mol=${d.clf_settings.samples_per_mol}, noise_max=${d.clf_settings.noise_max}).`;
      } else {
        el.textContent = `Classifier status: not trained. Click 'Train / Retrain LogReg' to enable Pure-ID. (hosted caps: samples/mol ≤ ${d.caps.samples_per_mol}, noise_max ≤ ${d.caps.noise_max})`;
      }
    } catch {
      document.getElementById("clfStatusText").textContent = "Classifier status: unknown.";
    }
  }

  async function runMixture() {
    try {
      setStatus("Running mixture…");

      const payload = {
        molA: document.getElementById("molA").value,
        molB: document.getElementById("molB").value,
        ratio: parseFloat(document.getElementById("ratio").value),
        std: parseFloat(document.getElementById("std").value),
        noise: parseFloat(document.getElementById("noise").value),
        drift: parseFloat(document.getElementById("drift").value),
      };

      const res = await fetch("/api/generate_detect", {
        method: "POST",
        headers: {"Content-Type":"application/json"},
        body: JSON.stringify(payload)
      });

      const data = await res.json();
      if (!res.ok) {
        setStatus("Error.");
        setResults(`Error:\n${data.error || "Unknown"}`);
        return;
      }

      const trace = {
        x: data.wn,
        y: data.y,
        type: "scatter",
        mode: "lines",
        name: data.label,
        line: { width: 2 }
      };

      renderPlotly([trace], "Spectrum", "Wavenumber (cm⁻¹)", "Intensity");
      setMainTitle(data.label, `std=${data.params.std}, noise=${data.params.noise}, drift=${data.params.drift}`);

      let out = "";
      out += `Top overlaps (state / swap proxy)\n`;
      out += data.topk.map(r => `${r.mol} | overlap=${r.overlap.toFixed(4)} | P0=${r.p0.toFixed(4)}`).join("\n");

      out += "\n\nMixture estimates (STATE)\n";
      out += "NNLS:\n" + (data.mixture_estimate_nnls_state||[]).map(r => `${r.mol}: ${(100*r.fraction).toFixed(1)}%`).join("\n");
      out += "\nRidge:\n" + (data.mixture_estimate_ridge_state||[]).map(r => `${r.mol}: ${(100*r.fraction).toFixed(1)}%`).join("\n");

      out += "\n\nMixture estimates (RAW intensity)\n";
      out += "NNLS:\n" + (data.mixture_estimate_nnls_raw||[]).map(r => `${r.mol}: ${(100*r.fraction).toFixed(1)}%`).join("\n");
      out += "\nRidge:\n" + (data.mixture_estimate_ridge_raw||[]).map(r => `${r.mol}: ${(100*r.fraction).toFixed(1)}%`).join("\n");

      if (data.is_pure) {
        out += "\n\nPure ID (LogReg)\n";
        if (!data.clf_trained || !data.pure_id || data.pure_id.trained === false) {
          out += `${data.pure_id?.message || "LogReg classifier not trained yet."}\n`;
          out += `Overlap winner (still available): ${data.pure_id?.overlap_winner || "n/a"}\n`;
        } else {
          out += `Overlap winner: ${data.pure_id.overlap_winner}\n`;
          out += `LogReg winner:  ${data.pure_id.logreg_winner}\n`;
          out += `(trained: noise_max=${data.pure_id.train_noise_max}, samples/mol=${data.pure_id.train_samples_per_mol})\n`;
          out += "Top-3:\n" + (data.pure_id.logreg_top3||[]).map(r => `${r.mol}: ${(100*r.prob).toFixed(1)}%`).join("\n");
        }
      }

      setResults(out);

      overlapBar = renderBar(
        "barOverlap", overlapBar,
        data.topk.map(r => r.mol),
        data.topk.map(r => r.overlap),
        "Top overlaps (cosine similarity)", 1.0
      );

      const mixTop = data.mixture_estimate_nnls_raw || [];
      mixBar = renderBar(
        "barMix", mixBar,
        mixTop.map(r => r.mol),
        mixTop.map(r => r.fraction),
        "Mixture estimate (NNLS on RAW)", 1.0
      );

      setStatus("Mixture complete.");
      refreshClassifierStatus();
    } catch (e) {
      setStatus(`JS error: ${e}`);
    }
  }

  async function runRatioSweep() {
    try {
      setStatus("Running ratio sweep…");
      document.getElementById("downloadRatio").disabled = true;

      const payload = {
        molA: document.getElementById("molA").value,
        molB: document.getElementById("molB").value,
        steps: parseInt(document.getElementById("ratioSteps").value),
        std: parseFloat(document.getElementById("std").value),
        noise: parseFloat(document.getElementById("noise").value),
        drift: parseFloat(document.getElementById("drift").value),
      };

      const res = await fetch("/api/ratio_sweep", {
        method: "POST",
        headers: {"Content-Type":"application/json"},
        body: JSON.stringify(payload)
      });

      const d = await res.json();
      if (!res.ok) {
        setStatus("Error.");
        setResults(`Error:\n${d.error || "Unknown"}`);
        return;
      }

      lastRatioSweep = d;

      const traces = [
        { x: d.r, y: d.r, type: "scatter", mode: "lines", name: "Reference y=x", line: { width: 2, dash: "dash" } },
        { x: d.r, y: d.nnls_A_raw, type: "scatter", mode: "lines", name: "NNLS (RAW) Â", line: { width: 3 } },
        { x: d.r, y: d.nnls_A_state, type: "scatter", mode: "lines", name: "NNLS (STATE) Â", line: { width: 3 } },
        { x: d.r, y: d.overlap_A, type: "scatter", mode: "lines", name: "Overlap(A, ψ)", line: { width: 2 } },
        { x: d.r, y: d.ridge_A_raw, type: "scatter", mode: "lines", name: "Ridge (RAW) Â", visible: "legendonly", line: { width: 2 } },
        { x: d.r, y: d.ridge_A_state, type: "scatter", mode: "lines", name: "Ridge (STATE) Â", visible: "legendonly", line: { width: 2 } },
        { x: d.r, y: d.overlap_B, type: "scatter", mode: "lines", name: "Overlap(B, ψ)", visible: "legendonly", line: { width: 2 } }
      ];

      renderPlotly(traces, "Ratio sweep", "True fraction of A", "Estimate / similarity");
      setMainTitle(
        `Ratio sweep: ${d.molA} + ${d.molB}`,
        `steps=${d.steps}, std=${d.params.std}, noise=${d.params.noise}, drift=${d.params.drift}, ridge λ=${d.ridge_lambda}`
      );

      setResults(
        `Ratio sweep complete.\n\n` +
        `Default view emphasizes:\n` +
        `- RAW NNLS (classical linear-mixture estimate)\n` +
        `- STATE NNLS (quantum-framed estimate)\n` +
        `- Overlap(A, ψ) as similarity score\n\n` +
        `Use the Plotly legend to reveal Ridge and Overlap(B, ψ).`
      );

      document.getElementById("downloadRatio").disabled = false;
      setStatus("Ratio sweep complete.");
    } catch (e) {
      setStatus(`JS error: ${e}`);
    }
  }

  async function runNoiseSweep() {
    try {
      setStatus("Running noise sweep…");
      document.getElementById("downloadNoise").disabled = true;

      const payload = {
        molA: document.getElementById("molA").value,
        molB: document.getElementById("molB").value,
        ratio: parseFloat(document.getElementById("noiseRatio").value),
        noise_max: parseFloat(document.getElementById("noiseMax").value),
        steps: parseInt(document.getElementById("noiseSteps").value),
        trials: parseInt(document.getElementById("noiseTrials").value),
        std: parseFloat(document.getElementById("std").value),
        drift: parseFloat(document.getElementById("drift").value),
        seed: 123
      };

      const res = await fetch("/api/noise_sweep", {
        method: "POST",
        headers: {"Content-Type":"application/json"},
        body: JSON.stringify(payload)
      });

      const d = await res.json();
      if (!res.ok) {
        setStatus("Error.");
        setResults(`Error:\n${d.error || "Unknown"}`);
        return;
      }

      lastNoiseSweep = d;

      const traces = [
        { x: d.noise, y: d.mae_nnls_raw, type: "scatter", mode: "lines", name: "NNLS MAE (RAW)", line: { width: 3 } },
        { x: d.noise, y: d.mae_nnls_state, type: "scatter", mode: "lines", name: "NNLS MAE (STATE)", line: { width: 3 } },
        { x: d.noise, y: d.mae_ridge_raw, type: "scatter", mode: "lines", name: "Ridge MAE (RAW)", visible: "legendonly", line: { width: 2 } },
        { x: d.noise, y: d.mae_ridge_state, type: "scatter", mode: "lines", name: "Ridge MAE (STATE)", visible: "legendonly", line: { width: 2 } }
      ];

      renderPlotly(traces, "Noise sweep", "Noise level", "Mean absolute error (MAE)");
      setMainTitle(
        `Noise sweep: ${d.molA} + ${d.molB} (true A=${d.ratio})`,
        `steps=${d.steps}, trials=${d.trials}, std=${d.params.std}, drift=${d.params.drift}, noise_max=${d.noise_max}`
      );

      setResults(
        `Noise sweep complete.\n\n` +
        `Lower MAE is better.\n` +
        `Default view emphasizes RAW vs STATE NNLS.\n` +
        `Use the Plotly legend to reveal Ridge curves.`
      );

      document.getElementById("downloadNoise").disabled = false;
      setStatus("Noise sweep complete.");
    } catch (e) {
      setStatus(`JS error: ${e}`);
    }
  }

  async function retrain() {
    try {
      const statusEl = document.getElementById("retrainStatus");
      statusEl.textContent = "training…";
      setStatus("Training / Retraining LogReg…");

      const payload = {
        samples_per_mol: parseInt(document.getElementById("trainSamples").value),
        noise_max: parseFloat(document.getElementById("trainNoiseMax").value),
      };

      const res = await fetch("/api/retrain_clf", {
        method: "POST",
        headers: {"Content-Type":"application/json"},
        body: JSON.stringify(payload)
      });

      const contentType = res.headers.get("content-type") || "";
      let d;

      if (contentType.includes("application/json")) {
        d = await res.json();
      } else {
        const txt = await res.text();
        statusEl.textContent = "server error";
        setStatus(`Retrain failed: ${txt.slice(0, 160)}`);
        return;
      }

      if (!res.ok || !d.ok) {
        statusEl.textContent = `error: ${d.error || "unknown"}`;
        setStatus("Train / Retrain error.");
        return;
      }

      statusEl.textContent = `ok (samples/mol=${d.clf_settings.samples_per_mol}, noise_max=${d.clf_settings.noise_max})`;
      setStatus("Classifier training complete.");
      refreshClassifierStatus();
    } catch (e) {
      document.getElementById("retrainStatus").textContent = `JS error: ${e}`;
      setStatus("Retrain JS error.");
    }
  }

  function downloadRatio() {
    if (!lastRatioSweep) return;
    downloadCSV(
      ratioSweepCSV(lastRatioSweep),
      `ratio_sweep_${lastRatioSweep.molA}_${lastRatioSweep.molB}_std${lastRatioSweep.params.std}_noise${lastRatioSweep.params.noise}.csv`
    );
  }

  function downloadNoise() {
    if (!lastNoiseSweep) return;
    downloadCSV(
      noiseSweepCSV(lastNoiseSweep),
      `noise_sweep_${lastNoiseSweep.molA}_${lastNoiseSweep.molB}_ratio${lastNoiseSweep.ratio}_std${lastNoiseSweep.params.std}.csv`
    );
  }

  document.getElementById("runMixture").addEventListener("click", runMixture);
  document.getElementById("runRatioSweep").addEventListener("click", runRatioSweep);
  document.getElementById("runNoiseSweep").addEventListener("click", runNoiseSweep);
  document.getElementById("retrain").addEventListener("click", retrain);

  document.getElementById("downloadRatio").addEventListener("click", downloadRatio);
  document.getElementById("downloadNoise").addEventListener("click", downloadNoise);

  refreshClassifierStatus();
});