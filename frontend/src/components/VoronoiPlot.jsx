import React, { useEffect, useMemo, useRef } from "react";
import * as d3 from "d3";

function clusterColor(cluster) {
  const palette = ["#3b82f6", "#22c55e", "#f97316", "#a78bfa", "#facc15", "#06b6d4"];
  return palette[Math.abs(cluster) % palette.length];
}

export default function VoronoiPlot({ points, centroids, width = 500, height = 400 }) {
  const svgRef = useRef(null);

  const bounds = useMemo(() => {
    if (!points?.length) return { xMin: 0, xMax: 1, yMin: 0, yMax: 1 };
    const xs = points.map((p) => p.x);
    const ys = points.map((p) => p.y);
    return { xMin: Math.min(...xs), xMax: Math.max(...xs), yMin: Math.min(...ys), yMax: Math.max(...ys) };
  }, [points]);

  const scaleX = (x) => ((x - bounds.xMin) / (bounds.xMax - bounds.xMin || 1)) * width;
  const scaleY = (y) => height - ((y - bounds.yMin) / (bounds.yMax - bounds.yMin || 1)) * height;

  useEffect(() => {
    if (!svgRef.current) return;

    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();

    // Scales for axes/grid (points themselves still use scaleX/scaleY below).
    const xScale = d3.scaleLinear().domain([bounds.xMin, bounds.xMax]).range([0, width]);
    const yScale = d3.scaleLinear().domain([bounds.yMin, bounds.yMax]).range([height, 0]);

    // Gridlines (subtle)
    svg
      .append("g")
      .attr("transform", `translate(0,${height})`)
      .call(d3.axisBottom(xScale).ticks(6).tickSize(-height).tickFormat(""))
      .selectAll("line")
      .attr("stroke", "rgba(148,163,184,0.15)");
    svg
      .append("g")
      .call(d3.axisLeft(yScale).ticks(6).tickSize(-width).tickFormat(""))
      .selectAll("line")
      .attr("stroke", "rgba(148,163,184,0.15)");

    // Axes (labels)
    svg
      .append("g")
      .attr("transform", `translate(0,${height})`)
      .call(d3.axisBottom(xScale).ticks(6).tickSize(3).tickPadding(6))
      .selectAll("text")
      .attr("fill", "rgba(148,163,184,0.95)");
    svg
      .append("g")
      .call(d3.axisLeft(yScale).ticks(6).tickSize(3).tickPadding(6))
      .selectAll("text")
      .attr("fill", "rgba(148,163,184,0.95)");

    // Voronoi cells from centroid points.
    const centroidXY = (centroids || []).map((c) => [scaleX(c.x), scaleY(c.y)]);
    if (centroidXY.length >= 2) {
      const delaunay = d3.Delaunay.from(centroidXY);
      const voronoi = delaunay.voronoi([0, 0, width, height]);

      const cells = centroidXY.map((_, i) => voronoi.cellPolygon(i)).filter(Boolean);
      cells.forEach((poly, i) => {
        const path = "M" + poly.map((p) => `${p[0].toFixed(2)},${p[1].toFixed(2)}`).join("L") + "Z";
        svg
          .append("path")
          .attr("d", path)
          .attr("fill", clusterColor(i))
          .attr("fill-opacity", 0.08)
          .attr("stroke", clusterColor(i))
          .attr("stroke-opacity", 0.15);
      });
    }

    // Centroids
    (centroids || []).forEach((c, i) => {
      svg
        .append("circle")
        .attr("cx", scaleX(c.x))
        .attr("cy", scaleY(c.y))
        .attr("r", 6)
        .attr("fill", "rgba(255,255,255,0.93)")
        .attr("stroke", clusterColor(i))
        .attr("stroke-width", 2);
    });

    // Normal points
    (points || []).forEach((p, i) => {
      if (p.isRare) return;
      svg
        .append("circle")
        .attr("cx", scaleX(p.x))
        .attr("cy", scaleY(p.y))
        .attr("r", 2.7)
        .attr("fill", clusterColor(p.cluster))
        .attr("opacity", 0.55)
        .attr("stroke", "rgba(0,0,0,0)");
    });

    // Rare points on top
    (points || []).forEach((p) => {
      if (!p.isRare) return;
      svg
        .append("circle")
        .attr("cx", scaleX(p.x))
        .attr("cy", scaleY(p.y))
        .attr("r", 6)
        .attr("fill", "#f97316")
        .attr("opacity", 0.95)
        .attr("stroke", "rgba(255,255,255,0.7)")
        .attr("stroke-width", 1.6);
    });
  }, [points, centroids, width, height, bounds]);

  return <svg ref={svgRef} width={width} height={height} className="bg-gray-950 border border-gray-800 rounded" />;
}

