# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

React + Vite + Tailwind CSS in `frontend/`, served by a FastAPI backend in `backend/` that trains a PyTorch Geometric model.

## Users

- **Thesis researchers** loading authorized incident records, training, and judging whether the graph model earns its place.
- **Panel members and local planners** reviewing area-level forecasts on a shared screen in a lit room. Most are not machine-learning people.

## Product Purpose

Show how many incidents are expected per area next period, which areas meet the hotspot rule, and how far to trust that, compared with simpler methods on weeks the model never saw.

## Positioning

The answer and the evidence against it sit side by side: the same screen that shows a forecast shows what really happened in past weeks and whether a plain average would have done as well.

## Operating Context

Desktop or tablet, often projected. Also opened on phones.

## Capabilities and Constraints

- Two views of one dataset: the map, and the accuracy comparison. A third screen adds data.
- Synthetic data is labelled on every screen that shows it, inside the map as well as above it.
- Area-level counts only. No wording that calls a place dangerous or criminal; "expected incidents" and "flagged", never "risk score".
- Copy is plain English. Technical names appear only where they identify a method.

## Accessibility

WCAG 2.2 AA. The map has an equivalent sortable list; colour is never the only signal.
