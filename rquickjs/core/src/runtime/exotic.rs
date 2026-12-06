use crate::qjs;

/// The exotic methods of the exotic Rust classes: one static table, the same in every runtime,
/// so that a copy of a runtime's memory points at it too (the engine only reads it).
static EXOTIC_METHODS: qjs::JSClassExoticMethods = qjs::JSClassExoticMethods {
    get_own_property: Some(crate::class::ffi::exotic_get_own_property),
    get_own_property_names: Some(crate::class::ffi::exotic_get_own_property_names),
    delete_property: Some(crate::class::ffi::exotic_delete_property),
    define_own_property: None, // TODO: Implement
    has_property: Some(crate::class::ffi::exotic_has_property),
    set_property: Some(crate::class::ffi::exotic_set_property),
    get_property: Some(crate::class::ffi::exotic_get_property),
    get_prototype: None,
    set_prototype: None,
    is_extensible: None,
    prevent_extensions: None,
};

#[derive(Debug)]
pub(crate) struct ExoticMethodsHolder;

impl ExoticMethodsHolder {
    pub fn new() -> Self {
        Self
    }

    pub(crate) fn as_ptr(&self) -> *mut qjs::JSClassExoticMethods {
        (&EXOTIC_METHODS as *const qjs::JSClassExoticMethods).cast_mut()
    }
}
