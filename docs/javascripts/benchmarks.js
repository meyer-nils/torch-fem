// Interactive benchmark plots of the performance page: one per `.benchmark` element,
// showing time and memory of the problem named by its `data-problem`.
(() => {
  const script = document.currentScript;
  const PLOTLY = "https://cdn.plot.ly/plotly-basic-2.35.2.min.js";
  const COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22"];
  const PRECONDITIONERS = { amg: "AMG", jacobi: "Jacobi", none: "no preconditioner" };
  // Shared axis ranges, so that the problems compare directly.
  const RANGE = { dofs: [1e4, 1e7], time: [0.01, 100], memory: [0.1, 100] };
  // Common device memory sizes in GB, marked in the memory plot for orientation.
  const MEMORY_GUIDES = [8, 16, 32];

  // "cg | iterative | amg | torch | cpu" -> "CG, AMG"
  const solver = (text) => {
    const [method, , preconditioner] = text.split(" | ");
    return method === "direct" ? "Direct" : `${method.toUpperCase()}, ${PRECONDITIONERS[preconditioner]}`;
  };

  // Time and memory trace of one machine
  const traces = (ds, color, visible) => {
    const gpu = ds.device === "cuda";
    const head = `<b>${ds.hardware}</b><br>%{x:,} DOFs (N = %{customdata[0]})<br>`;
    const shared = {
      x: ds.rows.map((r) => r.dofs),
      mode: "lines+markers",
      line: { color, dash: gpu ? "solid" : "dash" },
      customdata: ds.rows.map((r) => [r.N, r.fwd_s, r.bwd_s, solver(r.solver)]),
      visible,
    };
    return [
      {
        ...shared,
        y: ds.rows.map((r) => r.setup_s + r.fwd_s + r.bwd_s),
        hovertemplate: `${head}%{y:.2f} s total<br>%{customdata[1]:.2f} s forward, %{customdata[2]:.2f} s backward<br>%{customdata[3]}<extra></extra>`,
      },
      {
        ...shared,
        y: ds.rows.map((r) => (gpu ? r.peak_vram_mb : r.peak_ram_mb) / 1024),
        xaxis: "x2",
        yaxis: "y2",
        hovertemplate: `${head}%{y:.1f} GB ${gpu ? "VRAM" : "RAM"}<extra></extra>`,
      },
    ];
  };

  // Colors follow the light or dark scheme of the page.
  const layout = () => {
    const style = getComputedStyle(document.body);
    // Resolved by the browser, as Plotly cannot read the `hsla(225deg, ...)` of the dark scheme.
    const themeColor = (name) => {
      const probe = document.body.appendChild(document.createElement("span"));
      probe.style.color = `var(${name})`;
      const resolved = getComputedStyle(probe).color;
      probe.remove();
      return resolved;
    };
    const foreground = themeColor("--md-default-fg-color");
    const light = themeColor("--md-default-fg-color--light");
    const axis = (title, range, power) => ({
      title: { text: title },
      type: "log",
      range: range.map(Math.log10),
      dtick: 1,
      exponentformat: power ? "power" : "none",
      gridcolor: themeColor("--md-default-fg-color--lightest"),
      linecolor: foreground,
      mirror: true,
      ticks: "outside",
      tickcolor: foreground,
      minor: { ticks: "outside", ticklen: 2, tickcolor: foreground, showgrid: false },
    });
    return {
      grid: { rows: 1, columns: 2, pattern: "independent" },
      xaxis: axis("Degrees of freedom", RANGE.dofs, true),
      xaxis2: axis("Degrees of freedom", RANGE.dofs, true),
      yaxis: axis("Time (s)", RANGE.time, false),
      yaxis2: axis("Peak memory (GB)", RANGE.memory, false),
      showlegend: false,
      shapes: MEMORY_GUIDES.map((gb) => ({
        type: "line",
        layer: "below",
        xref: "x2 domain",
        x0: 0,
        x1: 1,
        yref: "y2",
        y0: gb,
        y1: gb,
        line: { color: light, width: 1.5 },
      })),
      // On a log axis, an annotation takes the logarithm of its position.
      annotations: MEMORY_GUIDES.map((gb) => ({
        text: `${gb} GB`,
        showarrow: false,
        xref: "x2 domain",
        x: 1,
        xanchor: "right",
        yref: "y2",
        y: Math.log10(gb),
        yanchor: "top",
        font: { size: 10, color: light },
      })),
      margin: { t: 10, r: 10, b: 50, l: 60 },
      font: { family: style.fontFamily, color: foreground },
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      hovermode: "closest",
      // Keeps the zoom when the plot is redrawn.
      uirevision: true,
    };
  };

  document.addEventListener("DOMContentLoaded", async () => {
    const plots = [...document.querySelectorAll(".benchmark")];
    if (!plots.length) return;
    const library = new Promise((resolve) => {
      const element = document.createElement("script");
      element.src = PLOTLY;
      element.onload = resolve;
      document.head.append(element);
    });
    const url = new URL("../images/benchmark/results.json", script.src);
    const [results] = await Promise.all([fetch(url).then((r) => r.json()), library]);
    // One color per machine on all plots
    const machines = [...new Set(Object.values(results).flat().map((ds) => ds.hardware))];
    const color = (ds) => COLORS[machines.indexOf(ds.hardware) % COLORS.length];

    const draws = plots.map((plot) => {
      const datasets = results[plot.dataset.problem];
      const hidden = new Set();
      // Leaves two roughly square plot areas at any page width.
      plot.style.aspectRatio = "2.1";
      const draw = () =>
        Plotly.react(
          plot,
          datasets.flatMap((ds) => traces(ds, color(ds), !hidden.has(ds.hardware))),
          layout(),
          { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"] },
        );

      // Legend of tags that hide and show their machine, one row per device
      const legend = document.createElement("div");
      legend.className = "benchmark-legend";
      for (const [label, gpu] of [["CPU", false], ["GPU", true]]) {
        const row = document.createElement("div");
        row.innerHTML = `<span class="label">${label}</span> `;
        for (const ds of datasets.filter((ds) => (ds.device === "cuda") === gpu)) {
          const button = document.createElement("button");
          button.className = "tag active";
          button.textContent = ds.hardware;
          button.style.setProperty("--c", color(ds));
          button.onclick = () => {
            hidden[button.classList.toggle("active") ? "delete" : "add"](ds.hardware);
            draw();
          };
          row.append(button, " ");
        }
        legend.append(row);
      }
      plot.after(legend);
      draw();
      return draw;
    });

    new MutationObserver(() => draws.forEach((draw) => draw())).observe(document.body, {
      attributes: true,
      attributeFilter: ["data-md-color-scheme"],
    });
  });
})();
