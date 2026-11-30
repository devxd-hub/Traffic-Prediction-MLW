'use client';
import { Search, Bell } from 'lucide-react';
export default function Topbar() {
    return <header className="topbar">
        <div className="crumb"><span>Workspace</span><b>/</b><strong>Overview</strong></div>
        <div className="top-actions"><div className="searchbox"><Search size={15}/><span>Search
            dashboard</span><kbd>Cmd K</kbd></div>
            <button className="icon-btn" aria-label="Notifications"><Bell size={17}/></button><div
            className="avatar">RG</div></div>
        </header>;
    }