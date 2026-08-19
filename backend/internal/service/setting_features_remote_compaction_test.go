package service

import (
	"context"
	"testing"

	"github.com/Wei-Shaw/sub2api/internal/config"
)

func TestRemoteCompactionEmulationSettingsGetSetRoundTrip(t *testing.T) {
	repo := newRuntimeSettingRepoStub()
	svc := NewSettingService(repo, &config.Config{})
	ctx := context.Background()
	def, err := svc.GetRemoteCompactionEmulationSettings(ctx)
	if err != nil {
		t.Fatalf("get default: %v", err)
	}
	if def.Mode != "" || def.Models != "" {
		t.Fatalf("default not empty: %+v", def)
	}
	if err := svc.SetRemoteCompactionEmulationSettings(ctx, &RemoteCompactionEmulationSettings{
		Mode: RemoteCompactionEmulationModeGeneric, Models: " deepseek-* ,qwen ",
	}); err != nil {
		t.Fatalf("set: %v", err)
	}
	got, err := svc.GetRemoteCompactionEmulationSettings(ctx)
	if err != nil {
		t.Fatalf("get after set: %v", err)
	}
	if got.Mode != RemoteCompactionEmulationModeGeneric || got.Models != "deepseek-*,qwen" {
		t.Fatalf("roundtrip mismatch: %+v", got)
	}
}

func TestRemoteCompactionEmulationSettingsValidation(t *testing.T) {
	repo := newRuntimeSettingRepoStub()
	svc := NewSettingService(repo, &config.Config{})
	ctx := context.Background()
	if err := svc.SetRemoteCompactionEmulationSettings(ctx, &RemoteCompactionEmulationSettings{Mode: "bogus"}); err == nil {
		t.Fatalf("invalid mode must be rejected")
	}
}

func TestRemoteCompactionEmulationEffectiveSettingsFallsToEnv(t *testing.T) {
	repo := newRuntimeSettingRepoStub()
	svc := NewSettingService(repo, &config.Config{})
	ctx := context.Background()
	eff, err := svc.GetRemoteCompactionEmulationEffectiveSettings(ctx)
	if err != nil {
		t.Fatalf("get effective: %v", err)
	}
	if eff.Mode != "" {
		t.Fatalf("no DB + no env => empty mode, got %q", eff.Mode)
	}
}
