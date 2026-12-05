"use client";

import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";

const POINTS_PER_RING = 600;
const RIBS = 16;

type RingConfig = {
  radius: number;
  offsetY: number;
  amplitude: number;
  frequency: number;
  speed: number;
  color: string;
  opacity: number;
  size: number;
  spin: number;
};

const RINGS: RingConfig[] = [
  {
    radius: 2.22,
    offsetY: -1.08,
    amplitude: 0.1,
    frequency: 6,
    speed: 0.42,
    color: "#111111",
    opacity: 0.72,
    size: 0.09,
    spin: 0.35,
  },
  {
    radius: 2.7,
    offsetY: 0,
    amplitude: 0.15,
    frequency: 4,
    speed: -0.34,
    color: "#0007cb",
    opacity: 0.98,
    size: 0.115,
    spin: 1.15,
  },
  {
    radius: 3.18,
    offsetY: 1.08,
    amplitude: 0.11,
    frequency: 8,
    speed: 0.26,
    color: "#585858",
    opacity: 0.8,
    size: 0.09,
    spin: 2.05,
  },
];

const waveFunction = `
  float phase = uTime * uSpeed + uPhase;

  float radial =
    uRadius +
    sin(aTheta * uFrequency * 0.55 + phase * 0.8) * uAmplitude * 0.6;

  float wave =
    sin(aTheta * uFrequency + phase) * uAmplitude +
    cos(aTheta * 2.0 - phase * 0.7) * uAmplitude * 0.32;

  vec3 transformed = vec3(
    cos(aTheta) * radial,
    wave,
    sin(aTheta) * radial
  );
`;

const vertexShader = `
  uniform float uTime;
  uniform float uRadius;
  uniform float uAmplitude;
  uniform float uFrequency;
  uniform float uSpeed;
  uniform float uPhase;

  attribute float aTheta;

  void main() {
    ${waveFunction}

    gl_Position = projectionMatrix * modelViewMatrix * vec4(transformed, 1.0);
  }
`;

const lineFragmentShader = `
  uniform vec3 uColor;
  uniform float uOpacity;

  void main() {
    gl_FragColor = vec4(uColor, uOpacity);
  }
`;

const pointVertexShader = `
  uniform float uTime;
  uniform float uRadius;
  uniform float uAmplitude;
  uniform float uFrequency;
  uniform float uSpeed;
  uniform float uPhase;
  uniform float uSize;

  attribute float aTheta;

  void main() {
    ${waveFunction}

    vec4 mvPosition = modelViewMatrix * vec4(transformed, 1.0);
    gl_PointSize = uSize * (300.0 / -mvPosition.z);
    gl_Position = projectionMatrix * mvPosition;
  }
`;

const pointFragmentShader = `
  uniform vec3 uColor;
  uniform float uOpacity;

  void main() {
    vec2 center = gl_PointCoord - 0.5;
    float distanceToCenter = length(center);

    if (distanceToCenter > 0.5) discard;

    float alpha = smoothstep(0.5, 0.12, distanceToCenter);
    gl_FragColor = vec4(uColor, alpha * uOpacity);
  }
`;

const ribVertexShader = `
  uniform float uTime;

  attribute float aTheta;
  attribute float aY;
  attribute float aRadius;
  attribute float aAmplitude;
  attribute float aFrequency;
  attribute float aSpeed;
  attribute float aPhase;
  attribute float aSpin;

  void main() {
    float phase = uTime * aSpeed + aPhase;

    float radial =
      aRadius +
      sin(aTheta * aFrequency * 0.55 + phase * 0.8) * aAmplitude * 0.6;

    float wave =
      sin(aTheta * aFrequency + phase) * aAmplitude +
      cos(aTheta * 2.0 - phase * 0.7) * aAmplitude * 0.32;

    vec3 transformed = vec3(
      cos(aTheta) * radial,
      wave + aY,
      sin(aTheta) * radial
    );

    float c = cos(aSpin);
    float s = sin(aSpin);

    transformed.xz = mat2(c, -s, s, c) * transformed.xz;

    gl_Position = projectionMatrix * modelViewMatrix * vec4(transformed, 1.0);
  }
`;

const ribFragmentShader = `
  uniform vec3 uColor;
  uniform float uOpacity;

  void main() {
    gl_FragColor = vec4(uColor, uOpacity);
  }
`;

function pseudoRandom(seed: number) {
  const value = Math.sin(seed * 127.1 + 311.7) * 43758.5453;
  return value - Math.floor(value);
}

function Ribs({ animate }: { animate: boolean }) {
  const materialRef = useRef<THREE.ShaderMaterial>(null);

  const geometry = useMemo(() => {
    const segments = (RINGS.length - 1) * RIBS;
    const positions = new Float32Array(segments * 2 * 3);
    const thetas = new Float32Array(segments * 2);
    const offsets = new Float32Array(segments * 2);
    const radii = new Float32Array(segments * 2);
    const amplitudes = new Float32Array(segments * 2);
    const frequencies = new Float32Array(segments * 2);
    const speeds = new Float32Array(segments * 2);
    const phases = new Float32Array(segments * 2);
    const spins = new Float32Array(segments * 2);

    let vertex = 0;

    for (let ring = 0; ring < RINGS.length - 1; ring += 1) {
      const lower = RINGS[ring];
      const upper = RINGS[ring + 1];

      for (let rib = 0; rib < RIBS; rib += 1) {
        const theta = (rib / RIBS) * Math.PI * 2;

        for (const [side, config] of [lower, upper].entries()) {
          thetas[vertex] = theta;
          offsets[vertex] = config.offsetY;
          radii[vertex] = config.radius;
          amplitudes[vertex] = config.amplitude;
          frequencies[vertex] = config.frequency;
          speeds[vertex] = config.speed;
          phases[vertex] = (ring + side) * 1.7;
          spins[vertex] = config.spin;
          vertex += 1;
        }
      }
    }

    const nextGeometry = new THREE.BufferGeometry();
    nextGeometry.setAttribute(
      "position",
      new THREE.BufferAttribute(positions, 3),
    );
    nextGeometry.setAttribute("aTheta", new THREE.BufferAttribute(thetas, 1));
    nextGeometry.setAttribute("aY", new THREE.BufferAttribute(offsets, 1));
    nextGeometry.setAttribute("aRadius", new THREE.BufferAttribute(radii, 1));
    nextGeometry.setAttribute(
      "aAmplitude",
      new THREE.BufferAttribute(amplitudes, 1),
    );
    nextGeometry.setAttribute(
      "aFrequency",
      new THREE.BufferAttribute(frequencies, 1),
    );
    nextGeometry.setAttribute("aSpeed", new THREE.BufferAttribute(speeds, 1));
    nextGeometry.setAttribute("aPhase", new THREE.BufferAttribute(phases, 1));
    nextGeometry.setAttribute("aSpin", new THREE.BufferAttribute(spins, 1));

    return nextGeometry;
  }, []);

  const uniforms = useMemo(
    () => ({
      uTime: { value: 0 },
      uColor: { value: new THREE.Color("#c9c4bc") },
      uOpacity: { value: 0.85 },
    }),
    [],
  );

  useFrame((state) => {
    if (!materialRef.current) return;
    materialRef.current.uniforms.uTime.value = animate
      ? state.clock.elapsedTime
      : 0;
  });

  return (
    <lineSegments geometry={geometry} frustumCulled={false}>
      <shaderMaterial
        ref={materialRef}
        uniforms={uniforms}
        vertexShader={ribVertexShader}
        fragmentShader={ribFragmentShader}
        transparent
        depthWrite={false}
      />
    </lineSegments>
  );
}

function WaveRing({
  index,
  active,
  animate,
}: {
  index: number;
  active: boolean;
  animate: boolean;
}) {
  const config = RINGS[index];
  const groupRef = useRef<THREE.Group>(null);
  const lineMaterialRef = useRef<THREE.ShaderMaterial>(null);
  const pointMaterialRef = useRef<THREE.ShaderMaterial>(null);

  const geometry = useMemo(() => {
    const positions = new Float32Array(POINTS_PER_RING * 3);
    const thetas = new Float32Array(POINTS_PER_RING);

    for (let i = 0; i < POINTS_PER_RING; i += 1) {
      const theta = (i / POINTS_PER_RING) * Math.PI * 2;
      positions[i * 3] = Math.cos(theta) * config.radius;
      positions[i * 3 + 1] = 0;
      positions[i * 3 + 2] = Math.sin(theta) * config.radius;
      thetas[i] = theta;
    }

    const nextGeometry = new THREE.BufferGeometry();
    nextGeometry.setAttribute(
      "position",
      new THREE.BufferAttribute(positions, 3),
    );
    nextGeometry.setAttribute("aTheta", new THREE.BufferAttribute(thetas, 1));

    return nextGeometry;
  }, [config]);

  const lineUniforms = useMemo(
    () => ({
      uTime: { value: 0 },
      uRadius: { value: config.radius },
      uAmplitude: { value: config.amplitude },
      uFrequency: { value: config.frequency },
      uSpeed: { value: config.speed },
      uPhase: { value: index * 1.7 },
      uColor: { value: new THREE.Color(config.color) },
      uOpacity: { value: config.opacity },
    }),
    [config, index],
  );

  const pointUniforms = useMemo(
    () => ({
      uTime: { value: 0 },
      uRadius: { value: config.radius },
      uAmplitude: { value: config.amplitude },
      uFrequency: { value: config.frequency },
      uSpeed: { value: config.speed },
      uPhase: { value: index * 1.7 },
      uColor: { value: new THREE.Color(config.color) },
      uOpacity: { value: config.opacity },
      uSize: { value: config.size },
    }),
    [config, index],
  );

  useEffect(() => {
    const lineMaterial = lineMaterialRef.current;
    const pointMaterial = pointMaterialRef.current;
    if (!lineMaterial || !pointMaterial) return;

    lineMaterial.uniforms.uOpacity.value = active
      ? Math.min(1, config.opacity + 0.2)
      : config.opacity;
    pointMaterial.uniforms.uOpacity.value = active
      ? 1
      : config.opacity * 0.9;
    pointMaterial.uniforms.uSize.value = active
      ? config.size * 1.7
      : config.size;
  }, [active, config]);

  useFrame((state, delta) => {
    const elapsed = animate ? state.clock.elapsedTime : 0;
    const lineMaterial = lineMaterialRef.current;
    const pointMaterial = pointMaterialRef.current;
    if (lineMaterial) lineMaterial.uniforms.uTime.value = elapsed;
    if (pointMaterial) pointMaterial.uniforms.uTime.value = elapsed;

    if (groupRef.current) {
      const targetScale = active ? 1.03 : 1;
      const nextScale = THREE.MathUtils.damp(
        groupRef.current.scale.x,
        targetScale,
        8,
        delta,
      );
      groupRef.current.scale.setScalar(nextScale);
    }
  });

  return (
    <group
      ref={groupRef}
      position={[0, config.offsetY, 0]}
      rotation={[0, config.spin, 0]}
    >
      <lineLoop geometry={geometry} frustumCulled={false}>
        <shaderMaterial
          ref={lineMaterialRef}
          uniforms={lineUniforms}
          vertexShader={vertexShader}
          fragmentShader={lineFragmentShader}
          transparent
          depthWrite={false}
        />
      </lineLoop>
      <points geometry={geometry} frustumCulled={false}>
        <shaderMaterial
          ref={pointMaterialRef}
          uniforms={pointUniforms}
          vertexShader={pointVertexShader}
          fragmentShader={pointFragmentShader}
          transparent
          depthWrite={false}
        />
      </points>
    </group>
  );
}

function Atmosphere({ animate }: { animate: boolean }) {
  const points = useRef<THREE.Points>(null);

  const { geometry, material } = useMemo(() => {
    const positions = new Float32Array(220 * 3);

    for (let i = 0; i < 220; i += 1) {
      positions[i * 3] = (pseudoRandom(i * 3 + 1) - 0.5) * 8.4;
      positions[i * 3 + 1] = (pseudoRandom(i * 3 + 2) - 0.5) * 4.6;
      positions[i * 3 + 2] = (pseudoRandom(i * 3 + 3) - 0.5) * 8.4;
    }

    const nextGeometry = new THREE.BufferGeometry();
    nextGeometry.setAttribute(
      "position",
      new THREE.BufferAttribute(positions, 3),
    );

    const nextMaterial = new THREE.PointsMaterial({
      color: "#c9c4bc",
      size: 0.018,
      transparent: true,
      opacity: 0.6,
      depthWrite: false,
      sizeAttenuation: true,
    });

    return { geometry: nextGeometry, material: nextMaterial };
  }, []);

  useFrame((_, delta) => {
    if (!animate || !points.current) return;
    points.current.rotation.y += delta * 0.02;
  });

  return <points ref={points} geometry={geometry} material={material} />;
}

function Scene({
  active,
  animate,
}: {
  active: number | null;
  animate: boolean;
}) {
  const group = useRef<THREE.Group>(null);
  const spin = useRef(0);
  const viewport = useThree((state) => state.viewport);
  const fit = Math.min(1, (viewport.width * 0.44) / 3.35);

  useFrame((state, delta) => {
    if (!group.current) return;

    if (animate) {
      spin.current += delta * 0.05;
    }

    const targetX = 0.22 + (animate ? state.pointer.y * 0.08 : 0);
    const targetZ = -0.06 + (animate ? state.pointer.x * 0.05 : 0);
    const targetY = spin.current + (animate ? state.pointer.x * 0.12 : 0);

    group.current.rotation.x = THREE.MathUtils.damp(
      group.current.rotation.x,
      targetX,
      4,
      delta,
    );
    group.current.rotation.y = THREE.MathUtils.damp(
      group.current.rotation.y,
      targetY,
      4,
      delta,
    );
    group.current.rotation.z = THREE.MathUtils.damp(
      group.current.rotation.z,
      targetZ,
      3,
      delta,
    );
  });

  return (
    <group
      ref={group}
      rotation={[0.22, 0, -0.06]}
      scale={[fit, 1, fit]}
    >
      <Ribs animate={animate} />
      {RINGS.map((ring, index) => (
        <WaveRing
          key={ring.color}
          index={index}
          active={active === index}
          animate={animate}
        />
      ))}
      <Atmosphere animate={animate} />
    </group>
  );
}

export function VoiceField({
  active = null,
  animate = true,
}: {
  active?: number | null;
  animate?: boolean;
}) {
  return (
    <div className="h-full w-full" aria-hidden="true">
      <Canvas
        dpr={[1, 1.75]}
        camera={{ position: [0, 1.15, 7.1], fov: 42 }}
        gl={{
          alpha: true,
          antialias: true,
          powerPreference: "high-performance",
        }}
        style={{ touchAction: "pan-y" }}
        onCreated={({ gl }) => gl.setClearColor(0x000000, 0)}
      >
        <Scene active={active} animate={animate} />
      </Canvas>
    </div>
  );
}
