using UnrealBuildTool;

public class LumenDeformerTrain : ModuleRules
{
	public LumenDeformerTrain(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.NoPCHs;  // two small files: the shared editor header alone took over 9 minutes to compile
		PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine", "MLDeformerFramework" });
		PrivateDependencyModuleNames.AddRange(new string[] {
			"MLDeformerFrameworkEditor", "UnrealEd", "Slate", "SlateCore", "Persona", "PropertyEditor", "GeometryCache",
			"EditorFramework", "AnimationEditMode", "AdvancedPreviewScene", "PythonScriptPlugin", "InputCore" });
	}
}
