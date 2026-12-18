# Edge-to-server sensor-fusion architecture

![architecture](../web/architecture.svg)

```mermaid
flowchart LR
  subgraph Sensors["Sensors (per zone)"]
    CAM[IP camera 1080p H.265 15 fps]
    MIC[Microphone 16 kHz]
  end
  subgraph Edge["Jetson Orin edge node"]
    DEC[NVDEC + VIC<br/>HW decode, 3x3 area scale 96x96]
    PRE[Pre-analysis<br/>AGC, motion channels, motion-change gate]
    AFE[Audio front-end<br/>1 s log-mel, 0.5 s hop]
    ENG[INT8 engines<br/>video CNN + audio CNN, batched N streams]
    SH[FP32 shadow check 1/3 of batches]
    FUS[Sensor fusion<br/>k-of-n debounce, rule pairing, noisy-OR, cooldown]
    HL[Health and fallback controller<br/>precision ladder, load shedding, sensor health]
    EV[Event builder JSON v1.0<br/>store-and-forward uplink]
  end
  subgraph Server["Central AI server"]
    ING[Ingest API<br/>schema validation]
    BOARD[Situation board<br/>MES / SCADA hooks]
    VER[Heavy verification on snapshots<br/>on demand]
    OPS[Fleet ops: health, OTA, recalibration]
  end
  CAM --> DEC --> PRE --> ENG
  MIC --> AFE --> ENG
  ENG --> FUS --> EV -->|JSON events, kbit/s| ING --> BOARD --> VER
  ENG <--> SH --> HL
  HL -. degrade / escalate .-> ENG
  HL -. modality flags .-> FUS
  OPS -. config / models .-> Edge
```

## Data contract (edge → server)

```json
{"schema":"1.0","event_id":"jetson-orin-nx-01-00000042","ts":1766073600.4,"device_id":"jetson-orin-nx-01",
 "zone":"robot-cell","source":"fused","type":"electrical_arc_fault","severity":"critical","confidence":0.998,
 "model":{"name":"preanalysis-v1","precision":"int8","runtime":"onnxruntime"},
 "modalities":{"video":{"class":"spark","p":0.99},"audio":{"class":"impact","p":1.0}},
 "evidence":{"snapshot":true,"clip_s":4}}
```

- Sources are `video`, `audio`, `fused` or `health`. Severities are `info`, `low`, `medium`, `high` or `critical`.
- Health events (heartbeat, camera_blind, precision_escalated, load_level_changed …) share the same schema. The server therefore always knows the node's operating mode.
- Validation lives in `jetson_sim/events.py` and has no dependencies. The ingest server rejects malformed events (HTTP 207 with a rejected count).

## Fusion rules (`jetson_sim/fusion.py`)

| Video | Audio | Situation | Severity |
|---|---|---|---|
| spark | impact | electrical_arc_fault | critical |
| smoke | leak | gas_leak_or_fire | critical |
| smoke | alarm | fire_alarm_confirmed | critical |
| intrusion | alarm | safety_zone_breach | high |
| jam | bearing_fault | drive_train_failure | high |
| jam | impact | conveyor_jam_collision | high |

Fused confidence is a noisy-OR: `1 - (1 - p_v)(1 - p_a)`.
When one modality is degraded, events from the remaining modality carry `degraded: [...]` and their confidence is multiplied by 0.85.

## Why the split works
- The edge sends **what happened**, not **what it saw**. A typical fused event is about 314 B. One second of a 1080p H.265 stream is about 400 kB.
- Heavy models stay on the server and run **on demand**: only high and critical events attach a snapshot or clip reference.
- Every edge decision is observable. Heartbeats carry precision mode, SoC temperature, load level, queue depth, p95 latency and raw-equivalent bytes, so the server can audit the claimed bandwidth saving.
