import React, { useEffect, useMemo, useRef } from "react";
import * as d3 from "d3";

function colorByCluster(cluster) {
  const palette = ["#60a5fa", "#34d399", "#fb923c", "#a78bfa", "#facc15", "#22d3ee"];
  if (cluster == null) return "#94a3b8";
  return palette[Math.abs(cluster) % palette.length];
}

export default function ScatterPlot({ points, width = 560, height = 460, centroids = [] }) {
  const svgRef = useRef(null);

  const bounds = useMemo(() => {
    if (!points?.length) return { xMin: 0, xMax: 1, yMin: 0, yMax: 1 };
    const xs = points.map((p) => p.x);
    const ys = points.map((p) => p.y);
    const pad = 1e-9;
    return {
      xMin: Math.min(...xs) - pad,
      xMax: Math.max(...xs) + pad,
      yMin: Math.min(...ys) - pad,
      yMax: Math.max(...ys) + pad,
    };
  }, [points]);

  useEffect(() => {
    if (!svgRef.current) return;
    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();

    const margin = { top: 18, right: 18, bottom: 28, left: 42 };
    const innerW = width - margin.left - margin.right;
    const innerH = height - margin.top - margin.bottom;

    const x = d3
      .scaleLinear()
      .domain([bounds.xMin, bounds.xMax])
      .range([0, innerW]);
    const y = d3
      .scaleLinear()
      .domain([bounds.yMin, bounds.yMax])
      .range([innerH, 0]);

    const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);

    // Background grid
    const gridX = d3.axisBottom(x).ticks(6).tickSize(-innerH).tickFormat("");
    const gridY = d3.axisLeft(y).ticks(6).tickSize(-innerW).tickFormat("");
    g.append("g").attr("class", "grid-x").call(gridX).selectAll("line").attr("stroke", "rgba(148,163,184,0.15)");
    g.append("g").attr("class", "grid-y").call(gridY).selectAll("line").attr("stroke", "rgba(148,163,184,0.15)");

    // Axes
    g.append("g")
      .attr("transform", `translate(0,${innerH})`)
      .call(d3.axisBottom(x).ticks(6).tickSize(3).tickPadding(6))
      .selectAll("text")
      .attr("fill", "rgba(148,163,184,0.95)");
    g.append("g")
      .call(d3.axisLeft(y).ticks(6).tickSize(3).tickPadding(6))
      .selectAll("text")
      .attr("fill", "rgba(148,163,184,0.95)");

    // Points (normal first)
    const normal = (points || []).filter((p) => !p.isRare);
    const rare = (points || []).filter((p) => p.isRare);

    g.append("g")
      .selectAll("circle.normal")
      .data(normal)
      .enter()
      .append("circle")
      .attr("class", "normal")
      .attr("cx", (d) => x(d.x))
      .attr("cy", (d) => y(d.y))
      .attr("r", 2.6)
      .attr("fill", (d) => colorByCluster(d.cluster))
      .attr("opacity", 0.55)
      .attr("stroke", "rgba(0,0,0,0)");

    // Centroids
    (centroids || []).forEach((c, i) => {
      g.append("circle")
        .attr("cx", x(c.x))
        .attr("cy", y(c.y))
        .attr("r", 5)
        .attr("fill", "rgba(255,255,255,0.92)")
        .attr("stroke", colorByCluster(i))
        .attr("stroke-width", 2);
    });

    // Rare points on top
    g.append("g")
      .selectAll("circle.rare")
      .data(rare)
      .enter()
      .append("circle")
      .attr("class", "rare")
      .attr("cx", (d) => x(d.x))
      .attr("cy", (d) => y(d.y))
      .attr("r", 6)
      .attr("fill", "#f97316")
      .attr("opacity", 0.95)
      .attr("stroke", "rgba(255,255,255,0.7)")
      .attr("stroke-width", 1.5);
  }, [points, centroids, width, height, bounds]);

  return <svg ref={svgRef} width={width} height={height} className="bg-gray-950 border border-gray-800 rounded" />;
}

