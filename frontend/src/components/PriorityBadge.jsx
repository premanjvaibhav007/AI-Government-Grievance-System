import React from 'react';
import { AlertTriangle, AlertCircle, Clock } from 'lucide-react';

export default function PriorityBadge({ priority, size = 'sm' }) {
  const p = (priority || 'P3').toUpperCase();

  const configs = {
    P1: {
      label: 'P1 - Immediate',
      bg: 'bg-red-50 text-red-700 border-red-200',
      icon: AlertTriangle,
      iconColor: 'text-red-600',
    },
    P2: {
      label: 'P2 - Expedited',
      bg: 'bg-amber-50 text-amber-700 border-amber-200',
      icon: AlertCircle,
      iconColor: 'text-amber-600',
    },
    P3: {
      label: 'P3 - Routine',
      bg: 'bg-emerald-50 text-emerald-700 border-emerald-200',
      icon: Clock,
      iconColor: 'text-emerald-600',
    },
  };

  const config = configs[p] || configs.P3;
  const Icon = config.icon;

  const sizeClass = size === 'lg' ? 'px-3 py-1 text-sm' : 'px-2 py-0.5 text-xs';

  return (
    <span className={`inline-flex items-center gap-1 rounded-md font-semibold border ${config.bg} ${sizeClass}`}>
      <Icon className="w-3.5 h-3.5" />
      <span>{config.label}</span>
    </span>
  );
}

